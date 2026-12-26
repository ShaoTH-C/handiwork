"""Compare the two searches from the same seeded Panda scenes."""
from statistics import median

import handiwork as hw


def main():
    print("error_mm mu search solved claims median_s median_path_mm max_N")
    for error, mu in [(2.5, 0.3), (5, 0.3), (12.5, 0.3), (5, 1.0)]:
        for method in ("belief", "spiral"):
            runs = [
                hw.run(
                    "insert", seed, robot="panda", search=method, clearance=0.0001,
                    camera_error=error / 1000, friction=mu, log=False,
                )
                for seed in range(1001, 1006)
            ]
            good = [r for r in runs if r.ok]
            print(error, mu, method, len(good), sum(r.claimed for r in runs),
                  round(median(r.time for r in good), 3) if good else "-",
                  round(median(1000 * r.path for r in good), 2) if good else "-",
                  max(r.peak_force for r in runs), flush=True)


if __name__ == "__main__":
    main()
