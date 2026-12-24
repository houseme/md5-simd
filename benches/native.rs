//! Compact native A/B probe for small test hosts. See docs/performance.md.
use md5::Digest;
use md5_simd::{DigestMd5, Md5, Md5Engine, Md5State, digest};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn measure<T>(mut op: impl FnMut() -> T) {
    let mut run = |n| {
        let start = Instant::now();
        for _ in 0..n {
            black_box(op());
        }
        start.elapsed()
    };
    let mut n = 1_u64;
    while run(n) < Duration::from_millis(10) {
        n *= 2;
    }
    for _ in 0..3 {
        run(n);
        let mut samples = [0_u128; 21];
        for t in &mut samples {
            *t = run(n).as_nanos();
        }
        samples.sort_unstable();
        print!(" {:.3}", samples[10] as f64 / n as f64);
    }
    println!();
}

/// Rotate stalls, odd byte counts and complete chunks between the lanes.
fn upload_rounds<'a>(inputs: &[&'a [u8]]) -> [Vec<&'a [u8]>; 4] {
    std::array::from_fn(|round| {
        inputs
            .iter()
            .enumerate()
            .map(|(i, &data)| match (i + round) % 8 {
                0 => &data[..0],
                1 => &data[..data.len() / 2],
                2 => &data[1..],
                3 => &data[..data.len() - 17],
                _ => data,
            })
            .collect()
    })
}

fn main() {
    let engine = Md5Engine::new();
    let arg = std::env::args()
        .skip(1)
        .find(|s| !s.starts_with('-'))
        .unwrap_or_else(|| "check".into());
    if arg == "check" {
        println!(
            "{} {} {} {}",
            std::env::consts::ARCH,
            engine.backend_name(),
            engine.simd_name(),
            engine.lanes()
        );
        for n in [4, 7, 8, 9, 15, 16, 17, 24, 32, 33, 64, 65] {
            let storage: Vec<Vec<u8>> = (0..n)
                .map(|i| (0..4097).map(|j| (17 * i + 31 * j) as u8).collect())
                .collect();
            let mut states = vec![Md5State::new(); n];
            let mut reference = vec![md5::Md5::new(); n];
            let mut out = vec![[0xa5; 16]; n + 1];
            let short: Vec<_> = storage
                .iter()
                .enumerate()
                .map(|(i, v)| &v[1..2 + i % 55])
                .collect();
            engine.hash_many_grouped(&short, &mut out);
            for (input, hash) in short.iter().zip(&out) {
                assert_eq!(hash.as_slice(), md5::Md5::digest(input).as_slice());
            }
            let full: Vec<_> = storage.iter().map(|v| &v[1..]).collect();
            let regular = [16, 48, 64, 4096, 55, 1, 8, 1024, 120, 8, 0]
                .into_iter()
                .map(|len| full.iter().map(|v| &v[..len]).collect::<Vec<_>>());
            for inputs in regular.chain(upload_rounds(&full)) {
                engine.hash_many(&inputs, &mut out);
                for (i, input) in inputs.iter().enumerate() {
                    assert_eq!(out[i].as_slice(), md5::Md5::digest(input).as_slice());
                    reference[i].update(input);
                }
                engine.update_many(&mut states, &inputs);
                engine.finalize_many(&states, &mut out);
                for i in 0..n {
                    assert_eq!(
                        out[i].as_slice(),
                        reference[i].clone().finalize().as_slice()
                    );
                }
                assert_eq!(out[n], [0xa5; 16]);
            }
        }
        println!("oracle ok");
        return;
    }
    let fields: Vec<_> = arg.split('-').collect();
    let n: usize = fields[1].parse().unwrap();
    let len: usize = fields[2].parse().unwrap();
    let data: Vec<Vec<u8>> = (0..n)
        .map(|lane| {
            let size = if fields[0] == "group" {
                len * (1 + lane % 2)
            } else {
                len
            };
            (0..size).map(|i| (i * 31 + lane) as u8).collect()
        })
        .collect();
    let inputs: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let mut outputs = vec![[0; 16]; n];
    let mut states = vec![Md5State::new(); n];
    print!("{arg}");
    match fields[0] {
        "one" => measure(|| digest(black_box(inputs[0]))),
        "stream" => measure(|| {
            let mut h = Md5::new();
            for chunk in black_box(inputs[0]).chunks(4096) {
                h.update(chunk);
            }
            h.finalize()
        }),
        "digest" => measure(|| {
            let mut h = DigestMd5::new();
            for chunk in black_box(inputs[0]).chunks(4096) {
                h.update(chunk);
            }
            h.finalize()
        }),
        "batch" => measure(|| {
            engine.hash_many(black_box(&inputs), &mut outputs);
            black_box(&outputs);
        }),
        "group" => measure(|| {
            engine.hash_many_grouped(black_box(&inputs), &mut outputs);
            black_box(&outputs);
        }),
        "snapshot" => {
            engine.update_many(&mut states, &inputs);
            measure(|| {
                engine.finalize_many(black_box(&states), &mut outputs);
                black_box(&outputs);
            });
        }
        "multi" | "uploads" => {
            let rounds = if fields[0] == "uploads" {
                assert!(len >= 64, "uploads requires at least one complete block");
                upload_rounds(&inputs)
            } else {
                std::array::from_fn(|_| inputs.clone())
            };
            measure(|| {
                states.fill(Md5State::new());
                for chunks in &rounds {
                    engine.update_many(&mut states, black_box(chunks));
                }
                engine.finalize_many(&states, &mut outputs);
                black_box(&outputs);
            })
        }
        _ => panic!("unknown workload"),
    }
}
