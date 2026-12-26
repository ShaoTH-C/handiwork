use hw_types::{fm, Pose};
use std::f64::consts::PI;

/// Second order Butterworth low-pass, starts settled on its first input.
#[derive(Clone, Debug)]
pub struct LowPass<const K: usize> {
    b: [f64; 3],
    a: [f64; 2],
    z: [[f64; 2]; K],
    y: [f64; K],
    live: bool,
}

impl<const K: usize> LowPass<K> {
    pub fn new(cutoff: f64, dt: f64) -> Self {
        let w = fm::tan(PI * cutoff * dt);
        let n = 1.0 / (1.0 + 2f64.sqrt() * w + w * w);
        let b = w * w * n;
        LowPass {
            b: [b, 2.0 * b, b],
            a: [2.0 * (w * w - 1.0) * n, (1.0 - 2f64.sqrt() * w + w * w) * n],
            z: [[0.0; 2]; K],
            y: [0.0; K],
            live: false,
        }
    }

    /// The next input counts as if it had always been there.
    pub fn restart(&mut self) {
        self.live = false;
    }

    pub fn step(&mut self, x: &[f64; K]) -> [f64; K] {
        let (b, a) = (self.b, self.a);
        for i in 0..K {
            let z = &mut self.z[i];
            if !self.live {
                *z = [x[i] * (1.0 - b[0]), x[i] * (b[2] - a[1])];
            }
            let y = b[0] * x[i] + z[0];
            *z = [b[1] * x[i] - a[0] * y + z[1], b[2] * x[i] - a[1] * y];
            self.y[i] = y;
        }
        self.live = true;
        self.y
    }
}

impl LowPass<7> {
    pub fn pose(&mut self, p: &Pose) -> Pose {
        let mut a = p.to_array();
        if (3..7).map(|i| a[i] * self.y[i]).sum::<f64>() < 0.0 {
            a[3..].iter_mut().for_each(|x| *x = -*x);
        }
        self.step(&a).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_and_start() {
        let mut f = LowPass::<1>::new(40.0, 1e-3);
        assert!((f.step(&[3.0])[0] - 3.0).abs() < 1e-14 && (f.step(&[3.0])[0] - 3.0).abs() < 1e-14);
        for (hz, gain) in [(4.0, 1.0), (40.0, 0.5f64.sqrt()), (200.0, 0.0)] {
            let mut peak = 0f64;
            for i in 0..2000 {
                let y = f.step(&[fm::sin(2.0 * PI * hz * f64::from(i) * 1e-3 + 0.3)])[0];
                if i > 1000 {
                    peak = peak.max(y.abs());
                }
            }
            assert!((peak - gain).abs() < 0.03, "{hz} Hz: {peak}");
        }
    }
}
