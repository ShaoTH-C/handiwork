"""Somebody pushes the board during the search, and later pulls the seated peg out and puts it back on the table."""

import handiwork as hw

run = hw.run(
    "insert",
    seed=1,
    disturb=[
        {"body": "board", "t": 5.3, "for": 0.5, "by": [0.05, 0.0, 0.0]},
        {"body": "part_peg16", "t": 12.0, "for": 0.6, "by": [0.0, 0.0, 0.05]},
        {"body": "part_peg16", "t": 12.6, "for": 1.0, "to": [0.45, 0.22, 0.031]},
    ],
)
for e in run.events:
    if e["kind"].startswith("skill"):
        print(f"{e['t']:6.2f} s  {e['skill']:<8}{e['kind'][6:]:<6}{e['detail']}")
board = run.log.poses["board"][:, 0]
print(f"board pushed by {(board[-1] - board[0]) * 1e3:.1f} mm")
print(run)
