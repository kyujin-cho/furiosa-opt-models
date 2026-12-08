//! How fast data memory lands from HBM: a weight-sized tensor into every slice, several times a
//! launch.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::{prelude::*, runtime::launch};

// Both clusters' 256 slices, 64 KiB of BF16 each: 32 MiB a landing.
axes![Half = 2, Slice = 256, Element = 32768];

type Weight = m![Half, Slice, Element];
type Landed = DmTensor<bf16, Chip, m![Half], m![Slice], m![Element]>;
type Sample = m![Half, Slice, Element % 16];

macro_rules! landings {
    ($name:ident, $count:expr) => {
        /// Landings of the weight, each read back in part so that none is dropped.
        #[device(chip = 1)]
        fn $name(
            device: &mut Device,
            weight: &HbmTensor<bf16, Chip, Weight>,
            output: &mut HbmTensor<bf16, Chip, Sample>,
        ) {
            for _ in 0..$count {
                let landed: Landed = weight.to_dm(&mut device.tdma);
                landed
                    .view()
                    .tile::<m![Element / 16], 1, m![
                        Element / 16 = 1 # (Element / 16), Element % 16
                    ]>(0)
                    .to_hbm_view(&mut device.tdma, output.view_mut());
            }
        }
    };
}

landings!(land_one, 1);
landings!(land_many, 17);

macro_rules! timed {
    ($device:expr, $kernel:ident, $weight:expr, $output:expr) => {{
        let mut best = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            launch($kernel, (&mut $device, $weight, &mut $output)).await.unwrap();
            best = best.min(started.elapsed().as_secs_f64());
        }
        best
    }};
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "profiles launches on a device"]
async fn landing_rate() {
    let mut device = Device::new(land_one.topology()).unwrap();
    let bytes = <Weight as M>::SIZE * 2;
    let host: HostTensor<bf16, Weight> =
        HostTensor::from_vec(vec![bf16::from_f32(1.0); <Weight as M>::SIZE]);
    let weight = host.to_hbm(&mut device.pdma).await.unwrap();
    let mut output =
        HostTensor::<bf16, Sample>::from_vec(vec![bf16::from_f32(0.0); <Sample as M>::SIZE])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let one = timed!(device, land_one, &weight, output);
    let many = timed!(device, land_many, &weight, output);
    let rate = 16.0 * bytes as f64 / (many - one) / 1e9;
    println!("one landing {:.3} ms, seventeen {:.3} ms: {rate:.0} GB/s", one * 1e3, many * 1e3);
}
