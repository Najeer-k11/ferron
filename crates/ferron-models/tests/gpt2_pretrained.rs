//! Pretrained GPT-2 small against an independent float64 numpy
//! implementation (scripts/gpt2_reference.py → tests/fixtures). Skipped
//! unless data/gpt2 exists (scripts/download_gpt2.sh). Slow in debug
//! builds; run with `--release`.

use ferron_models::{Gpt2, Sampling};
use ferron_tensor::Rng;
use ferron_tensor::json::Json;
use ferron_tensor::safetensors::SafeTensors;

const DATA: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/gpt2/model.safetensors"
);
const REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/gpt2_reference.json"
);

fn model() -> Option<Gpt2> {
    if !std::path::Path::new(DATA).exists() {
        eprintln!("skipping: GPT-2 weights not found (scripts/download_gpt2.sh)");
        return None;
    }
    Some(Gpt2::from_safetensors(&SafeTensors::read(DATA).unwrap()).unwrap())
}

fn usizes(j: &Json) -> Vec<usize> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn floats(j: &Json) -> Vec<f64> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|v| match v {
            Json::Number(s) => s.parse().unwrap(),
            _ => panic!("expected a number"),
        })
        .collect()
}

#[test]
fn matches_the_numpy_reference() {
    let Some(model) = model() else { return };
    assert_eq!(model.config(), ferron_models::Gpt2Config::small());
    let reference = Json::parse(&std::fs::read(REFERENCE).unwrap()).unwrap();
    let probes = usizes(reference.get("probes").unwrap());
    let vocab = 50257;
    let mut worst = 0.0f64;
    for (name, case) in reference.get("cases").unwrap().as_object().unwrap() {
        let ids = usizes(case.get("ids").unwrap());
        let logits = model.logits(&ids, 1).value().clone().into_vec();
        for (t, pos) in case
            .get("positions")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut check = |id: usize, want: f64| {
                let err = (f64::from(row[id]) - want).abs();
                worst = worst.max(err);
                assert!(
                    err < 2e-3,
                    "{name} position {t} token {id}: {} vs {want}",
                    row[id]
                );
            };
            let (top, top_logits) = (
                usizes(pos.get("top_ids").unwrap()),
                floats(pos.get("top_logits").unwrap()),
            );
            for (&id, &want) in top.iter().zip(&top_logits) {
                check(id, want);
            }
            for (&id, want) in probes.iter().zip(floats(pos.get("probe_logits").unwrap())) {
                check(id, want);
            }
            // The reference top-1 is Ferron's top-1 too.
            let argmax = (0..vocab)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap();
            assert_eq!(argmax, top[0], "{name} position {t}");
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max
                + row
                    .iter()
                    .map(|&v| (v as f64 - max).exp())
                    .sum::<f64>()
                    .ln();
            let want = floats(&Json::Array(vec![pos.get("logsumexp").unwrap().clone()]))[0];
            assert!(
                (lse - want).abs() < 2e-3,
                "{name} position {t}: logsumexp {lse} vs {want}"
            );
        }
        let greedy = model.generate(&ids, 20, Sampling::Greedy, &mut Rng::new(0));
        assert_eq!(
            greedy,
            usizes(case.get("greedy").unwrap()),
            "{name} greedy continuation"
        );
    }
    eprintln!("largest logit difference from the float64 reference: {worst:.2e}");
}
