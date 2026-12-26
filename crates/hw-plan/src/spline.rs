type Q = [f64; 7];

pub struct Spline {
    pub s: Vec<f64>,
    pub y: Vec<Q>,
    m: Vec<Q>,
}

fn map(f: impl FnMut(usize) -> f64) -> Q {
    std::array::from_fn(f)
}

impl Spline {
    pub fn new(s: Vec<f64>, y: Vec<Q>) -> Spline {
        let n = s.len();
        let mut m = vec![[0.0; 7]; n];
        let mut up = vec![0.0; n];
        for i in 1..n - 1 {
            let (h0, h1) = (s[i] - s[i - 1], s[i + 1] - s[i]);
            let w = 2.0 * (h0 + h1) - h0 * up[i - 1];
            up[i] = h1 / w;
            m[i] = map(|k| {
                let r = 6.0 * ((y[i + 1][k] - y[i][k]) / h1 - (y[i][k] - y[i - 1][k]) / h0);
                (r - h0 * m[i - 1][k]) / w
            });
        }
        for i in (1..n - 1).rev() {
            m[i] = map(|k| m[i][k] - up[i] * m[i + 1][k]);
        }
        Spline { s, y, m }
    }

    pub fn len(&self) -> f64 {
        self.s[self.s.len() - 1] - self.s[0]
    }

    pub fn at(&self, s: f64) -> (Q, Q, Q) {
        let i = self.s.partition_point(|x| *x <= s).clamp(1, self.s.len() - 1);
        let h = self.s[i] - self.s[i - 1];
        let (a, b) = ((self.s[i] - s) / h, (s - self.s[i - 1]) / h);
        let (y0, y1, m0, m1) = (&self.y[i - 1], &self.y[i], &self.m[i - 1], &self.m[i]);
        (
            map(|k| a * y0[k] + b * y1[k] + ((a * a * a - a) * m0[k] + (b * b * b - b) * m1[k]) * h * h / 6.0),
            map(|k| (y1[k] - y0[k]) / h + ((3.0 * b * b - 1.0) * m1[k] - (3.0 * a * a - 1.0) * m0[k]) * h / 6.0),
            map(|k| a * m0[k] + b * m1[k]),
        )
    }
}
