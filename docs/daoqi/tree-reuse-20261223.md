# Daoqi slot-based Analysis reuse
The original upstream commit, CUDA executable and weights remain untouched.
The opt-in executable uses one search per fixed slot on a shared neural
evaluator. It validates consecutive full history, rules, board and side;
only the chosen child is promoted. Root maxVisits remains a fixed total cap.
New and inherited child visits are stored separately in replay.

Legion CUDA qualification: Torus16, komi 3.5, noise enabled, 256 total root
visits; all 16 searches returned 255 child visits. Two independent slots
recorded inherited root visits [0,17,45,39,32,38,55,62] and
[0,19,32,29,21,119,100,167]. A stale turn was explicitly rejected.
Binary SHA256 9e35564498ab5444faa4fc3b99c915a2c4b020c7d6388fb7cf43aa43bd4cdd89.
Model SHA256 cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549.
This proves retained visits, not full-game throughput. No changes to
MCTS arithmetic, rules, model weights or Golden-2 adjudication. Root noise
still uses the existing native search parameters.

End-to-end supervised Orchestrator V2 smoke on Legion (commit 9043bb9,
Torus16, komi 3.5, two isolated games, 32 total root visits): 2/2 valid,
0 technical, 602 learner positions. 586/602 positions reused an existing
root, 6080 inherited child visits; game lengths 283 and 319. The original
16x16 dataset and model were unchanged. This small diagnostic is not a
full throughput benchmark.
