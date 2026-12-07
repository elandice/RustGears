//! 전역 시드를 쓰는 테스트 하나만 둔다: 같은 바이너리의 다른 테스트가 전역 난수열에 끼어들지 않게 하기 위함.

use rustgears::prelude::*;

#[test]
fn data_parallel_with_dropout_is_reproducible_under_a_fixed_seed() {
    let run = || {
        manual_seed(7);
        let dp = DataParallel::new(vec![Device::Cpu; 4], || {
            Sequential::new().add(Linear::new(16, 64)).add(Dropout::new(0.5)).add(Linear::new(64, 1))
        });
        let mut opt = Sgd::new(dp.parameters(), 0.01);
        let (x, y) = (Tensor::randn(&[64, 16]), Tensor::randn(&[64, 1]));
        (0..10).map(|_| dp.fit_batch(&x, &y, mse_loss, &mut opt).loss.to_bits()).collect::<Vec<_>>()
    };
    let first = run();
    for _ in 0..5 {
        assert_eq!(run(), first);
    }
}
