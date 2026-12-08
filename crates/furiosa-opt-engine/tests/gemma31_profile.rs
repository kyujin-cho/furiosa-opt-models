#![allow(dead_code, unused_imports)]
//! Calls over several cache groups: each group's attention operands planned under that group's
//! sliding window, each group's history and the rows a launch returns staged as Gemma 4's launch
//! reads them, each group's window as its paging binds it from the config, and Gemma 4's sliding
//! and full layers served in one launch a call, whose greedy tokens continue a prompt as the
//! reference's do, under the adaptive tiling a load holds it to.

use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{
    Batch, Cache, CacheSpec, Group, Groups, Instance, Keep, Kind, Limits, Pool, Request, Root,
    Rows, Served, Table,
};
use furiosa_opt_engine::registry::Implementation;
use furiosa_opt_engine::{Checkpoint, LoadError, Tiling};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::gemma4;
use furiosa_opt_models::models::decoder::launch::Tables;
use furiosa_opt_models::ops::attention::full::paged::{Options, Plan, Waves};
use furiosa_opt_models::ops::attention::gqa;
use furiosa_opt_models::ops::index::table::{BlockIndex, FIELDS};
use furiosa_opt_models::specialize::attention::WAVES;
use furiosa_opt_models::tensor::{
    cache::{self, Block},
    parallel::Chip,
};
use furiosa_opt_std::prelude::*;


/// What a call of Gemma 4's decoder is planned within: 64 rows up to the full group's context, the
/// sliding group attending the positions of its cache windows, both paged in blocks of 16
/// positions; one layer a group, of pages no plan reads.
fn limits() -> Limits {
    let positions = |windows: usize| windows * gqa::Cache::SIZE;
    let group = |layer, window| Group {
        pool: 0,
        layers: vec![layer],
        kind: Kind::Paged,
        window,
    };
    Limits {
        window: positions(gemma4::full::Windows::SIZE),
        rows: gemma4::Rows::SIZE,
        cache: CacheSpec {
            pools: vec![Pool {
                block: Block::SIZE,
                bytes: 64,
            }],
            groups: vec![
                group(0, Some(positions(gemma4::sliding::Windows::SIZE))),
                group(1, None),
            ],
        },
        adapters: 0,
    }
}

/// A request that appends `count` rows after `cached` positions on `blocks` in both groups,
/// keeping its last; a plan reads none of its token IDs.
fn appending(
    device: &Device,
    blocks: Vec<u32>,
    (cached, count): (usize, usize),
) -> io::Result<Request> {
    let bytes = count * Rows::<i32, m![1]>::bytes();
    let buffer = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
    Ok(Request {
        rows: vec![blocks.clone(), blocks],
        cached,
        tokens: Rows::new(&buffer, 0..count)?,
        keep: Keep::Last,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    })
}

/// Checks that group `group` of `limits` stages the history of `batch`, a call of `requests` in
/// call row order, in a table of `B` block IDs: each segment keeps its rows and cached positions,
/// and every block its rows read lies at its table start plus the block's index in its request.
fn reads<B: AxisName>(
    batch: &Batch<'_, ()>,
    (group, limits): (usize, &Limits),
    requests: &[Request],
) -> io::Result<()> {
    let [(segments, _), (blocks, _), ..] =
        batch.history::<gemma4::Rows, B>((group, Table::Blocks))?;
    let window = limits.cache.groups[group].window;
    let word = |value: usize| i32::try_from(value).unwrap();
    // The table is word-major, each word in a cell of its own.
    let cell = |segment: usize, field: usize| {
        segments[(field * gemma4::Rows::SIZE + segment) * <m![1 # 8] as M>::SIZE]
    };
    let mut start = 0;
    for (index, request) in requests.iter().enumerate() {
        let segment: [i32; FIELDS] = std::array::from_fn(|field| cell(index, field));
        let rows = request.tokens.len();
        let fields = [start, rows, request.cached].map(word);
        assert_eq!(segment[..3], fields, "group {group}, row {start}");
        // The device reads from the cache window holding the first row's first visible position.
        let low = window.map_or(0, |window| (request.cached + 1).saturating_sub(window));
        let first = low / gqa::Cache::SIZE * BlockIndex::SIZE;
        for block in first..(request.cached + rows).div_ceil(Block::SIZE) {
            let entry = usize::try_from(segment[3] + word(block)).unwrap();
            let id = word(request.rows[group][block] as usize);
            assert_eq!(
                blocks[entry], id,
                "group {group}, row {start}, block {block}"
            );
        }
        start += rows;
    }
    Ok(())
}


/// The I32 words of `buffer`, read back once the writes submitted before it completed.
async fn words(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<i32>> {
    let mut host = vec![0; buffer.size()];
    (buffer.to_host(&mut device.pdma).output(&mut host[..]).await).map_err(io::Error::other)?;
    Ok((host.as_chunks::<4>().0.iter())
        .map(|&word| i32::from_le_bytes(word))
        .collect())
}


/// Gemma 4's pagings of its two cache groups, bound from a config whose sliding layers attend back
/// `window` positions and whose groups turn as the published checkpoint's do.
fn pagings(device: &mut Device, window: usize) -> <gemma4::ForCausalLM as Root>::Groups {
    let config = serde_json::json!({
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
            "full_attention": {
                "rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25,
            },
        },
        "sliding_window": window, "max_position_embeddings": 262144,
    });
    let empty = tempfile::tempdir().unwrap();
    Checkpoint::new(empty.path(), Some(config))
        .unwrap()
        .load(device)
        .unwrap()
}


/// The published Gemma 4 checkpoint at the hub revision this test reads.
const GEMMA4: (&str, &str) = (
    "unsloth/gemma-4-12b-it-NVFP4",
    "b1f649734b34aa5575b03d186abd1b9be3d0d5c4",
);

/// "What is 2 + 2? Answer with just the number." in Gemma 4's chat template, in its tokens.
const PROMPT: [i32; 27] = [
    2, 105, 2364, 107, 3689, 563, 236743, 236778, 900, 236743, 236778, 236881, 25685, 607, 1164,
    506, 1548, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
];

/// The quantization reference's greedy continuation of `PROMPT`: the vLLM plugin's
/// `test_generation.reference_model` of the checkpoint, `generate(max_new_tokens=2, do_sample=False)`.
const CONTINUATION: [i32; 2] = [236812, 106];

/// Each group's history blocks, out of the eight the cache holds, in history order.
const BLOCKS: [u32; 3] = [5, 2, 7];

/// A second sequence's history blocks, none of which `BLOCKS` holds.
const OTHER: [u32; 3] = [1, 3, 4];

/// The directory of the hub checkpoint's files that `include` matches, fetched into the hub cache
/// once.
fn snapshot((repository, revision): (&str, &str), include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repository, "--revision", revision, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repository} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

/// A request of `tokens` appended after the `cached` positions of both groups' histories on
/// `blocks`, keeping the last.
async fn request(
    device: &mut Device,
    (blocks, cached): (&[u32], usize),
    tokens: &[i32],
) -> Request {
    let bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let ids = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Request {
        rows: vec![blocks.to_vec(), blocks.to_vec()],
        cached,
        tokens: Rows::new(&ids, 0..tokens.len()).unwrap(),
        keep: Keep::Last,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    }
}

/// The tokens `model` selects for the last rows of `requests`, appended in one call.
async fn kept(
    device: &mut Device,
    model: &dyn Served,
    cache: &Cache,
    requests: &[Request],
) -> Vec<i32> {
    let output = model.forward(device, cache, requests, &[]).await.unwrap();
    assert_eq!(output.shape, [requests.len()]);
    words(device, &output.buffer).await.unwrap()
}

/// The token `model` selects for the last of `tokens` appended after `cached` positions, the
/// call's one request.
async fn next(
    device: &mut Device,
    model: &dyn Served,
    cache: &Cache,
    (cached, tokens): (usize, &[i32]),
) -> i32 {
    let request = request(device, (&BLOCKS, cached), tokens).await;
    kept(device, model, cache, &[request]).await[0]
}





/// `model`'s greedy continuations of the reference prompt, as
/// [`continues_a_prompt_over_both_groups_as_the_reference`] states them.
fn continues(device: &mut Device, model: &dyn Served) {
    let limits = model.limits();
    let [sliding, full] = &limits.cache.groups[..] else {
        panic!("{:?}", limits.cache.groups);
    };
    assert_eq!(
        (sliding.layers.clone(), sliding.window),
        (
            (0..48).filter(|layer| (layer + 1) % 6 != 0).collect(),
            Some(1024)
        )
    );
    assert_eq!(
        (full.layers.clone(), full.window),
        ((0..48).filter(|layer| (layer + 1) % 6 == 0).collect(), None)
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let cache = Cache::new(&*device, &limits.cache, 8).unwrap();
        let first = next(&mut *device, model, &cache, (0, &PROMPT)).await;
        let second = next(&mut *device, model, &cache, (PROMPT.len(), &[first])).await;
        assert_eq!([first, second], CONTINUATION, "the prompt in one call");
        let mut stepped = Vec::new();
        for position in 0..PROMPT.len() + 1 {
            let token = PROMPT.get(position).copied().unwrap_or_else(|| stepped[0]);
            let token = next(&mut *device, model, &cache, (position, &[token])).await;
            if position + 1 >= PROMPT.len() {
                stepped.push(token);
            }
        }
        assert_eq!(stepped, CONTINUATION, "one position a call");
        let mut prompts = Vec::new();
        for blocks in [BLOCKS, OTHER] {
            prompts.push(request(&mut *device, (&blocks, 0), &PROMPT).await);
        }
        let firsts = kept(&mut *device, model, &cache, &prompts).await;
        let mut steps = Vec::new();
        for (blocks, &token) in [BLOCKS, OTHER].iter().zip(&firsts) {
            steps.push(request(&mut *device, (blocks, PROMPT.len()), &[token]).await);
        }
        let seconds = kept(&mut *device, model, &cache, &steps).await;
        let continued: Vec<_> = firsts
            .into_iter()
            .zip(seconds)
            .map(|(a, b)| [a, b])
            .collect();
        assert_eq!(continued, [CONTINUATION; 2], "two sequences a call");
    });
}



/// `model`'s calls by shape, as [`gemma_profile`] profiles them.
fn profile(device: &mut Device, model: &dyn Served) {
    use std::time::Instant;
    use tracing::Instrument;
    // Blocks of the history every sequence of a case shares; a decode row writes its position to
    // a block of its own after them.
    const SHARED: usize = 160;
    // Name, sequences, tokens a sequence, cached positions.
    const CASES: [(&str, usize, usize, usize); 8] = [
        ("decode-1-at-27", 1, 1, 27),
        ("decode-1-at-1024", 1, 1, 1024),
        ("decode-1-at-2187", 1, 1, 2187),
        ("decode-8-at-1024", 8, 1, 1024),
        ("decode-32-at-1024", 32, 1, 1024),
        ("decode-16-at-1024", 16, 1, 1024),
        ("chunk-32-at-0", 1, 32, 0),
        ("chunk-32-at-1024", 1, 32, 1024),
    ];
    let steps: usize =
        std::env::var("GEMMA_PROFILE_STEPS").map_or(20, |steps| steps.parse().unwrap());
    let wanted = std::env::var("GEMMA_PROFILE_CASES").unwrap_or_default();
    let limits = model.limits();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let cache = Cache::new(&*device, &limits.cache, SHARED + gemma4::Rows::SIZE).unwrap();
        let bytes: usize = cache.layers().iter().map(HbmBuffer::size).sum();
        println!("cache of {} blocks, {bytes} B", cache.blocks());
        let ids = |end: usize| (0..end).map(|id| id as u32);
        for (case, sequences, tokens, cached) in CASES {
            if !wanted.is_empty() && !wanted.split(',').any(|name| name == case) {
                continue;
            }
            let mut requests = Vec::with_capacity(sequences);
            for sequence in 0..sequences {
                let blocks: Vec<u32> = match tokens {
                    1 => (ids(cached / Block::SIZE).chain([(SHARED + sequence) as u32])).collect(),
                    _ => ids((cached + tokens).div_ceil(Block::SIZE)).collect(),
                };
                requests.push(request(&mut *device, (&blocks, cached), &vec![0; tokens]).await);
            }
            for sample in 0..=steps {
                let span = match sample {
                    0 => tracing::info_span!("warmup", case),
                    step => tracing::info_span!("forward", case, step),
                };
                let started = Instant::now();
                let tokens = async {
                    let output = (model.forward(&mut *device, &cache, &requests, &[]))
                        .instrument(tracing::info_span!("submit"))
                        .await
                        .unwrap();
                    (device.synchronize())
                        .instrument(tracing::info_span!("wait"))
                        .await
                        .unwrap();
                    (words(&mut *device, &output.buffer))
                        .instrument(tracing::info_span!("readback"))
                        .await
                        .unwrap()
                }
                .instrument(span)
                .await;
                println!(
                    "{case} step {sample}: {:.3} ms, first token {}",
                    started.elapsed().as_secs_f64() * 1e3,
                    tokens[0],
                );
            }
        }
    });
}

/// Records every span to `GEMMA_PROFILE_OUT` (default `npu.tsv`), a line each: `S id parent name
/// ns fields` as it opens (an NPU span's fields carry its cycles) and `C id ns` as it closes; a
/// kernel's name, written once on a `K label bytes name` line, is its label in the spans.
fn lines() -> tracing::subscriber::DefaultGuard {
    use tracing_subscriber::prelude::*;
    let path = std::env::var("GEMMA_PROFILE_OUT").unwrap_or_else(|_| "npu.tsv".into());
    let out = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let layer = Lines {
        out: std::sync::Mutex::new(out),
        base: std::time::Instant::now(),
        kernels: std::sync::Mutex::default(),
    };
    tracing::subscriber::set_default(tracing_subscriber::registry().with(layer))
}

struct Lines {
    out: std::sync::Mutex<std::io::BufWriter<std::fs::File>>,
    base: std::time::Instant,
    kernels: std::sync::Mutex<std::collections::HashSet<String>>,
}

/// A span's fields as `\tname=value` text, and the `K` line of a kernel it names first.
struct Fields<'a> {
    text: String,
    kernels: &'a std::sync::Mutex<std::collections::HashSet<String>>,
    named: String,
}

impl tracing::field::Visit for Fields<'_> {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        use std::hash::{Hash, Hasher};
        let label = match field.name() {
            "kernel" if value.contains("copy::__furiosa_opt_place") => "place".into(),
            "kernel" if value.contains("gemma4") => "root48".into(),
            "kernel" => {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                value.hash(&mut hasher);
                format!("kernel-{:016x}", hasher.finish())
            }
            _ => {
                self.text.push_str(&format!("\t{}={value}", field.name()));
                return;
            }
        };
        if self.kernels.lock().unwrap().insert(label.clone()) {
            let name: String = value.chars().take(400).collect();
            self.named = format!("K\t{label}\t{}\t{name}\n", value.len());
        }
        self.text.push_str(&format!("\tkernel={label}"));
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let text = format!("{value:?}");
        self.record_str(field, text.trim_matches('"'));
    }
}

impl<S> tracing_subscriber::Layer<S> for Lines
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_new_span(
        &self,
        attributes: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        use std::io::Write;
        let parent = match attributes.parent() {
            Some(parent) => Some(parent.clone()),
            None if attributes.is_contextual() => context.current_span().id().cloned(),
            None => None,
        };
        let mut fields = Fields {
            text: String::new(),
            kernels: &self.kernels,
            named: String::new(),
        };
        attributes.record(&mut fields);
        let line = format!(
            "{}S\t{}\t{}\t{}\t{}{}\n",
            fields.named,
            id.into_u64(),
            parent.map_or(0, |parent| parent.into_u64()),
            attributes.metadata().name(),
            self.base.elapsed().as_nanos(),
            fields.text
        );
        self.out.lock().unwrap().write_all(line.as_bytes()).unwrap();
    }

    fn on_close(&self, id: tracing::span::Id, _: tracing_subscriber::layer::Context<'_, S>) {
        use std::io::Write;
        let line = format!("C\t{}\t{}\n", id.into_u64(), self.base.elapsed().as_nanos());
        self.out.lock().unwrap().write_all(line.as_bytes()).unwrap();
    }
}

/// The 31B size's calls profiled as [`gemma_profile`] profiles the 12B's, its checkpoint the
/// directory `GEMMA31_CHECKPOINT` names.
#[test]
#[ignore = "reads a converted checkpoint from a local directory"]
fn gemma31_profile() {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let _spans = lines();
    let path = std::env::var("GEMMA31_CHECKPOINT").expect("GEMMA31_CHECKPOINT names the checkpoint");
    let source = Checkpoint::new(PathBuf::from(path), None).unwrap();
    let loading = std::time::Instant::now();
    let root: gemma4::large::ForCausalLM = source.load(&mut device).unwrap();
    println!("loaded in {:.1} s", loading.elapsed().as_secs_f64());
    profile(&mut device, &Instance::new(root, Tiling::Adaptive));
}

