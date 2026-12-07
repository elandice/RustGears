//! 연산 백엔드 추상화 인터페이스.
//!
//! 모든 [`Device`](super::Device)는 고성능 수치 연산 커널을 구현하는 `Backend` 트레이트로 연결됩니다.
//! 텐서는 호스트 메모리에 기본 데이터를 저장하며, 백엔드는 커널이 실행될 위치(Rayon CPU 멀티스레드, GPU 컴퓨트 셰이더 등)를 결정합니다.

/// 요소별 이항 연산자 (사칙연산).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// 덧셈 (`+`)
    Add,
    /// 뺄셈 (`-`)
    Sub,
    /// 곱셈 (`*`)
    Mul,
    /// 나눗셈 (`/`)
    Div,
}

impl BinaryOp {
    /// 두 스칼라 값에 연산자를 적용합니다.
    #[inline(always)]
    pub fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
        }
    }

    /// GPU 셰이더에서 사용하는 정수 연산자 식별 코드
    pub fn code(self) -> u32 {
        self as u32
    }
}

/// 요소별 단항 연산자 (수학 함수 및 활성화 함수).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// 부호 반전 (`-x`)
    Neg,
    /// 자연 지수 함수 (`e^x`)
    Exp,
    /// 자연로그 함수 (`ln(x)`)
    Log,
    /// ReLU 함수 (`max(0, x)`)
    Relu,
    /// 시그모이드 함수 (`1 / (1 + e^-x)`)
    Sigmoid,
    /// 쌍곡탄젠트 함수 (`tanh(x)`)
    Tanh,
    /// 제곱근 (`sqrt(x)`)
    Sqrt,
    /// GELU 근사 함수
    Gelu,
    /// 절댓값 (`|x|`)
    Abs,
}

/// 분기 없는 `tanh(x)` (루프 안에서 SIMD로 벡터화됨). 상대 오차 5e-7 이하이고 홀함수 성질
/// (`tanh(-x) = -tanh(x)`)과 `±inf`, NaN 처리는 표준 `tanh`와 같습니다.
///
/// `|x| < 0.625`에서는 다항식(Cephes `tanhf` 계수)을, 그 밖에서는 `1 - 2 / (e^{2|x|} + 1)`을 씁니다.
/// 지수 식만 쓰면 0 근처에서 뺄셈으로 유효 자릿수를 잃습니다.
#[inline(always)]
pub(crate) fn tanh_fast(x: f32) -> f32 {
    let z = x * x;
    let mut p = -5.704_988_7e-3;
    for c in [2.063_909e-2, -5.373_971_6e-2, 1.333_144_2e-1, -3.333_328e-1] {
        p = p * z + c;
    }
    let small = p * z * x + x;
    let large = 1.0 - 2.0 / (exp_fast(2.0 * x.abs()) + 1.0);
    // 두 식을 모두 계산하고 고름: 분기가 아닌 선택이라 벡터화됨. 부호는 입력에서 가져옴 (`-0.0` 포함)
    (if x.abs() < 0.625 { small } else { large }).copysign(x)
}

/// GELU 계산 상수: sqrt(2/pi)
const GELU_C: f32 = 0.797_884_6;

/// GELU 내부용 tanh: `1 - 2 / (e^{2z} + 1)`. 표준 `tanh`보다 약 4배 빠르고 절대 오차는 2e-7 이하입니다
/// (0 근처에서는 상대 오차가 커지므로 `Tanh` 연산 자체에는 쓰지 않음).
#[inline(always)]
fn gelu_tanh(z: f32) -> f32 {
    1.0 - 2.0 / (exp_fast(2.0 * z) + 1.0)
}

/// 분기 없는 `e^x` (루프 안에서 SIMD로 벡터화됨). 상대 오차 1e-7 이하이고, `e^0 = 1`은 정확하며
/// 넘침은 `inf`, 아래넘침은 0, NaN은 NaN으로 표준 `exp`와 같게 처리합니다.
///
/// `x = n·ln2 + r`로 나눠 `e^r`을 다항식으로 구하고 `2^n`을 곱합니다 (Cephes `expf` 계수).
#[inline(always)]
pub(crate) fn exp_fast(x: f32) -> f32 {
    // 범위 밖 입력을 잘라 둠: 89 이상은 결과가 inf, -104 이하는 0
    let x = x.clamp(-104.0, 89.0);
    // 큰 수를 더했다 빼서 반올림 (SSE2에는 벡터 반올림 명령이 없음)
    const ROUND: f32 = 12_582_912.0;
    let n = (x * std::f32::consts::LOG2_E + ROUND) - ROUND;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        p = p * r + c;
    }
    let y = p * r * r + r + 1.0;
    // 2^n을 둘로 나눠 곱함: 한 번에 곱하면 결과가 유한한데도 2^128이 inf가 됨
    let half = n as i32 >> 1;
    let pow2 = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
    y * pow2(half) * pow2(n as i32 - half)
}

impl UnaryOp {
    /// 스칼라 값에 단항 연산자를 적용합니다.
    #[inline(always)]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            UnaryOp::Neg => -x,
            UnaryOp::Exp => exp_fast(x),
            UnaryOp::Log => x.ln(),
            UnaryOp::Relu => x.max(0.0),
            UnaryOp::Sigmoid => 1.0 / (1.0 + exp_fast(-x)),
            UnaryOp::Tanh => tanh_fast(x),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Gelu => 0.5 * x * (1.0 + gelu_tanh(GELU_C * (x + 0.044715 * x * x * x))),
            UnaryOp::Abs => x.abs(),
        }
    }

    /// 입력 `x`와 출력 `y`가 주어졌을 때의 도함수 `dy/dx`를 계산합니다 (역전파용).
    #[inline(always)]
    pub fn derivative(self, x: f32, y: f32) -> f32 {
        match self {
            UnaryOp::Neg => -1.0,
            UnaryOp::Exp => y,
            UnaryOp::Log => 1.0 / x,
            UnaryOp::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            UnaryOp::Sigmoid => y * (1.0 - y),
            UnaryOp::Tanh => 1.0 - y * y,
            UnaryOp::Sqrt => 0.5 / y,
            UnaryOp::Gelu => {
                let inner = GELU_C * (x + 0.044715 * x * x * x);
                let t = gelu_tanh(inner);
                let dinner = GELU_C * (1.0 + 3.0 * 0.044715 * x * x);
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dinner
            }
            UnaryOp::Abs => {
                if x >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            }
        }
    }

    /// GPU 공유 셰이더 내에서 사용하는 단항 연산자 식별 코드 (이항 연산자 0..3과 구분하기 위해 10부터 시작)
    pub fn code(self) -> u32 {
        10 + self as u32
    }
}

/// 연산 백엔드 트레이트.
/// 다중 GPU 데이터 병렬 처리에서 여러 학습 레플리카가 동시 실행될 수 있도록 스레드 안전(`Send + Sync`)해야 합니다.
pub trait Backend: Send + Sync {
    /// 사람이 읽을 수 있는 백엔드 이름 (예: `"cpu (rayon x16)"` 또는 `"gpu:0 AMD Radeon (Vulkan)"`).
    fn name(&self) -> String;

    /// 행 우선(Row-major) 행렬 곱셈: `C[m,n] = A[m,k] @ B[k,n]`.
    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32>;

    /// 동일한 크기의 두 슬라이스에 대한 요소별 이항 연산.
    fn binary(&self, op: BinaryOp, a: &[f32], b: &[f32]) -> Vec<f32>;

    /// 슬라이스에 대한 요소별 단항 연산.
    fn unary(&self, op: UnaryOp, a: &[f32]) -> Vec<f32>;
}
