use crate::fm;

#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    spare: Option<f64>,
}

const MUL: u64 = 6364136223846793005;
const INC: u64 = 1442695040888963407;

impl Pcg32 {
    pub fn new(seed: u64) -> Pcg32 {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        Pcg32 { state: z ^ (z >> 31), spare: None }
    }

    pub fn next_u32(&mut self) -> u32 {
        let s = self.state;
        self.state = s.wrapping_mul(MUL).wrapping_add(INC);
        ((((s >> 18) ^ s) >> 27) as u32).rotate_right((s >> 59) as u32)
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        let hi = (self.next_u32() >> 5) as f64;
        let lo = (self.next_u32() >> 6) as f64;
        a + (b - a) * (hi * 67108864.0 + lo) / 9007199254740992.0
    }

    pub fn normal(&mut self) -> f64 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let r = (-2.0 * fm::ln(1.0 - self.uniform(0.0, 1.0))).sqrt();
        let (s, c) = fm::sin_cos(self.uniform(0.0, 2.0 * std::f64::consts::PI));
        self.spare = Some(r * s);
        r * c
    }
}
