use rustgears::autograd::is_grad_enabled;
use rustgears::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn rejects(f: impl FnOnce()) {
    assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
}

#[test]
fn tiny_parallel_batch_updates_master_batchnorm_statistics() {
    let model = DataParallel::new(vec![Device::Cpu; 4], || BatchNorm2d::new(1));
    let x = Tensor::from_slice(&[1., 2., 3., 4.], &[1, 1, 2, 2]);
    let y = Tensor::zeros_like(&x);
    let mut optimizer = Sgd::new(model.parameters(), 0.01);
    let report = model.fit_batch(&x, &y, mse_loss, &mut optimizer);
    assert_eq!(report.replicas.iter().map(|r| r.samples).collect::<Vec<_>>(), vec![1, 0, 0, 0]);
    assert!((model.module().running_mean.item() - 0.25).abs() < 1e-6);
    assert!(report.loss.is_finite());
}

#[test]
fn uneven_and_tiny_parallel_gradients_are_sample_weighted() {
    for (samples, workers) in [(5, 3), (2, 4)] {
        let model = DataParallel::new(vec![Device::Cpu; workers], || Linear::no_bias(1, 1));
        model.module().weight.copy_from_slice(&[2.]);
        model.broadcast_parameters();
        let x = Tensor::from_vec((1..=samples).map(|i| i as f32).collect(), &[samples, 1]);
        let y = Tensor::zeros_like(&x);
        let report = model.train_step(&x, &y, mse_loss);
        let expected = 4. * (1..=samples).map(|i| (i * i) as f32).sum::<f32>() / samples as f32;
        assert!((report.loss - expected).abs() < 1e-5);
        assert!((model.parameters()[0].grad_vec().unwrap()[0] - expected).abs() < 1e-5);
    }
}

#[test]
fn parallel_training_rejects_invalid_batch_shapes_before_work() {
    let model = DataParallel::new(vec![Device::Cpu; 2], || Linear::new(1, 1));
    rejects(|| {
        model.train_step(&Tensor::zeros(&[0, 1]), &Tensor::zeros(&[0, 1]), mse_loss);
    });
    rejects(|| {
        model.train_step(&Tensor::zeros(&[2, 1]), &Tensor::zeros(&[1, 1]), mse_loss);
    });
    rejects(|| {
        model.train_step(&Tensor::scalar(1.), &Tensor::scalar(1.), mse_loss);
    });
    assert!(model.parameters().iter().all(|p| p.grad().is_none()));
}

#[test]
fn normalization_rejects_broadcasted_feature_counts_and_zero_dimensions() {
    let layers: Vec<Box<dyn Module>> =
        vec![Box::new(BatchNorm1d::new(1)), Box::new(LayerNorm::new(1)), Box::new(RMSNorm::new(1))];
    for layer in layers {
        rejects(|| {
            layer.forward(&Tensor::ones(&[2, 2]));
        });
    }
    rejects(|| {
        BatchNorm2d::new(1).forward(&Tensor::ones(&[2, 2, 2, 2]));
    });
    rejects(|| {
        BatchNorm1d::new(0);
    });
    rejects(|| {
        BatchNorm2d::new(0);
    });
    rejects(|| {
        LayerNorm::new(0);
    });
    rejects(|| {
        RMSNorm::new(0);
    });
}

#[test]
fn empty_batchnorm_training_does_not_corrupt_running_statistics() {
    let layer = BatchNorm1d::new(2);
    rejects(|| {
        layer.forward(&Tensor::zeros(&[0, 2]));
    });
    assert_eq!(layer.running_mean.to_vec(), vec![0., 0.]);
    assert_eq!(layer.running_var.to_vec(), vec![1., 1.]);
    let spatial = BatchNorm2d::new(1);
    rejects(|| {
        spatial.forward(&Tensor::zeros(&[1, 1, 0, 2]));
    });
    assert_eq!(spatial.running_mean.item(), 0.);
    assert_eq!(spatial.running_var.item(), 1.);
}

#[test]
fn long_graph_chains_drop_without_overflowing_the_stack() {
    let leaf = Tensor::ones(&[1]).requires_grad_(true);
    let mut x = leaf.clone();
    for _ in 0..100_000 {
        x = x.add_scalar(1.0);
    }
    x.sum().backward();
    drop(x);
    assert_eq!(leaf.grad_vec().unwrap(), vec![1.0]);
}

#[test]
fn matmul_kernels_reject_mismatched_slice_lengths() {
    use rustgears::device::cpu::{cpu_matmul_into, cpu_matmul_nt_add_into, cpu_matmul_serial};
    rejects(|| cpu_matmul_into(&[1.0], &[1.0], &mut [0.0], 8, 8, 8));
    rejects(|| drop(cpu_matmul_serial(&[1.0], &[1.0], 8, 8, 8)));
    rejects(|| cpu_matmul_nt_add_into(&[1.0], &[1.0], &mut [0.0], 8, 8, 8));
}

#[test]
fn no_grad_nested_guards_restore_state_after_panic() {
    assert!(is_grad_enabled());
    no_grad(|| {
        assert!(!is_grad_enabled());
        no_grad(|| assert!(!is_grad_enabled()));
        assert!(!is_grad_enabled());
    });
    assert!(is_grad_enabled());
    rejects(|| {
        no_grad(|| {
            let _inner = NoGradGuard::new();
            assert!(!is_grad_enabled());
            panic!("test unwind restoration");
        })
    });
    assert!(is_grad_enabled());
    let x = Tensor::scalar(2.).requires_grad_(true);
    x.square().backward();
    assert_eq!(x.grad_vec().unwrap(), vec![4.]);
}

#[test]
fn npu_session_rejects_wrong_input_width() {
    let linear = Sequential::new().add(Linear::new(4, 8));
    let conv = Sequential::new().add(Conv2d::new(3, 2, 3));
    for provider in [ExecutionProvider::npu_int8(), ExecutionProvider::npu_fp16()] {
        let session = InferenceSession::from_module(&linear, provider).unwrap();
        assert_eq!(session.run(&Tensor::ones(&[2, 4])).shape(), [2, 8]);
        rejects(|| {
            session.run(&Tensor::ones(&[1, 5]));
        });
        let session = InferenceSession::from_module(&conv, provider).unwrap();
        rejects(|| {
            session.run(&Tensor::ones(&[1, 4, 5, 5]));
        });
    }
}

struct ChildrenOnly {
    norm: BatchNorm1d,
    drop: Dropout,
}

impl Module for ChildrenOnly {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.drop.forward(&self.norm.forward(x))
    }
    fn children(&self) -> Vec<(&str, &dyn Module)> {
        vec![("norm", &self.norm), ("drop", &self.drop)]
    }
}

#[test]
fn children_propagate_eval_mode_names_buffers_and_device() {
    let model = ChildrenOnly { norm: BatchNorm1d::new(8), drop: Dropout::new(0.5) };
    let names: Vec<String> = model.state_dict().into_iter().map(|(name, _)| name).collect();
    assert_eq!(names, ["norm.weight", "norm.bias", "norm.running_mean", "norm.running_var"]);
    model.eval();
    let out = model.forward(&Tensor::ones(&[1, 8]));
    assert!(out.to_vec().iter().all(|&v| v != 0.0), "Dropout stayed active after eval()");
    model.to(Device::Gpu(99));
    assert!(model.state_dict().iter().all(|(_, t)| t.device() == Device::Gpu(99)));
}

#[test]
fn on_does_not_move_a_shared_tensor() {
    let x = Tensor::ones(&[2, 2]);
    let moved = x.clone().on(Device::Gpu(99));
    assert_eq!((x.device(), moved.device()), (Device::Cpu, Device::Gpu(99)));
    assert_eq!(Tensor::ones(&[2]).on(Device::Gpu(99)).device(), Device::Gpu(99));
}

#[test]
fn at_rejects_wrong_rank_and_out_of_range_indices() {
    let t = Tensor::arange(6).reshape(&[2, 3]);
    assert_eq!(t.at(&[1, 2]), 5.0);
    rejects(|| {
        t.at(&[1]);
    });
    rejects(|| {
        t.at(&[0, 5]);
    });
}

#[test]
fn labels_and_token_ids_must_be_valid_integers() {
    let logits = Tensor::zeros(&[1, 3]);
    for bad in [-1.0, 1.7, 3.0, f32::NAN] {
        let target = Tensor::from_slice(&[bad], &[1]);
        rejects(|| {
            cross_entropy(&logits, &target);
        });
        rejects(|| {
            nll_loss(&logits, &target);
        });
        rejects(|| {
            Embedding::new(3, 2).forward(&target);
        });
    }
    assert_eq!(accuracy(&Tensor::from_slice(&[5., 0., 0.], &[1, 3]), &Tensor::from_slice(&[-1.0], &[1])), 0.0);
    assert!(cross_entropy(&logits, &Tensor::from_slice(&[2.0], &[1])).item().is_finite());
}

#[test]
fn one_error_type_covers_io_and_invalid_input_and_names_the_file() {
    fn run(model: &Sequential) -> rustgears::Result<()> {
        let _device: Device = "cpu".parse()?;
        InferenceSession::from_module(model, ExecutionProvider::Cpu)?;
        load_state_dict(model, "no_such_dir/missing.rtsc")
    }
    let model = Sequential::new().add(Linear::new(2, 2));
    match run(&model) {
        Err(Error::Io(error)) => {
            assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
            assert!(error.to_string().contains("missing.rtsc"), "{error}");
        }
        other => panic!("expected an io error, got {other:?}"),
    }
    assert!(matches!(Device::parse("tpu"), Err(Error::Invalid(_))));
    let unsupported = Sequential::new().add(LayerNorm::new(2));
    assert!(matches!(save_inference_model(&unsupported, "unused.rtim"), Err(Error::Invalid(_))));
    let boxed: Box<dyn std::error::Error> = Error::from("as a std error").into();
    assert_eq!(boxed.to_string(), "as a std error");
}

#[test]
fn shape_helpers_name_the_bad_argument() {
    fn message(f: impl FnOnce()) -> String {
        let panic = catch_unwind(AssertUnwindSafe(f)).unwrap_err();
        panic.downcast_ref::<String>().cloned().unwrap_or_default()
    }
    let t = Tensor::zeros(&[2, 3]);
    for (expected, text) in [
        ("index_rows", message(|| drop(t.index_rows(&[7])))),
        ("flatten", message(|| drop(t.flatten(5)))),
        ("unsqueeze", message(|| drop(t.unsqueeze(4)))),
        ("transpose", message(|| drop(t.transpose(0, 4)))),
        ("permute", message(|| drop(t.permute(&[0, 0])))),
    ] {
        assert!(text.contains(expected) && text.contains("[2, 3]"), "{expected}: {text}");
    }
}

#[test]
fn csv_loader_splits_target_column_and_reports_bad_rows_with_line_numbers() {
    let path = std::env::temp_dir().join(format!("rustgears_csv_{}.csv", std::process::id()));
    std::fs::write(&path, "a,b,label\r\n1, 2, 0\n\n3.5,4,1\n").unwrap();
    let dataset = TensorDataset::from_csv(&path, -1, true).unwrap();
    let (x, y) = dataset.tensors();
    assert_eq!((x.shape(), x.to_vec()), (&[2, 2][..], vec![1.0, 2.0, 3.5, 4.0]));
    assert_eq!((y.shape(), y.to_vec()), (&[2][..], vec![0.0, 1.0]));
    assert_eq!(TensorDataset::from_csv(&path, 0, true).unwrap().tensors().1.to_vec(), [1.0, 3.5]);

    let message = |text: &str, target: isize, header: bool| {
        std::fs::write(&path, text).unwrap();
        TensorDataset::from_csv(&path, target, header).err().unwrap().to_string()
    };
    assert!(message("1,2\n3,x\n", -1, false).contains(":2: 'x' is not a number"));
    assert!(message("1,2\n3\n", -1, false).contains(":2: expected 2 columns, found 1"));
    assert!(message("1,2\n", 2, false).contains("target column 2 is out of range"));
    assert!(message("a,b\n", -1, true).contains("no data rows"));
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(TensorDataset::from_csv(&path, -1, false), Err(Error::Io(_))));
}
