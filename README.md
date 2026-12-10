# neural-bp-fixed-point

Reproduction of Nachmani, Be'ery and Burshtein, *Learning to Decode Linear Codes Using Deep Learning* (Allerton 2016), with a fixed-point and bit-width analysis for hardware.

**Presentation:** https://ali-yazdanpanah.github.io/neural-bp-fixed-point/

## Findings

**BCH (63,45), 5 iterations** (paired Monte Carlo, ≥ 1,000 frame errors per point)

| Decoder | Eb/N0 for BER 10⁻³ |
| --- | --- |
| BP | 6.63 dB |
| Neural BP, the paper's exact weights (18,130 learned) | 5.72 dB |
| BP with one scaling factor | 5.69 dB |
| Normalized min-sum, one factor, 6-bit | 5.78 dB |
| Neural min-sum, paper weights, 6-bit | 5.80 dB |

- **The paper's gain reproduces:** neural BP is about 0.9 dB better than BP at BER 10⁻³.
- **It survives fixed point:** with 6 to 8-bit messages both min-sum decoders stay within about 0.05 dB of floating point; 5 bits costs about 0.1 dB, 4 bits 0.2 to 0.35 dB, and even 4-bit min-sum has half the BER of floating-point BP. The integer/fraction split is chosen on a separate noise set and BER is reported on fresh noise.
- **One scaling factor captures nearly all of it:** on BCH (63,45) the 18,130 learned weights add nothing over one factor in BER and are slightly worse in FER (paired z ≈ −5 to −11). On BCH (15,11) they add about 0.1 dB, also at 6 bits (6.47 vs 6.60 dB at BER 10⁻⁴).

**RTL and synthesis: one iteration of BCH (15,11), 6-bit messages**

| Design | Xilinx 7-series LUTs | vs NMS | Weight bits | ECP5 Fmax (median, 3 seeds) |
| --- | --- | --- | --- | --- |
| Normalized min-sum, α = 11/16 hard-wired | 3,471 | 1.0× | 0 | 26.2 MHz |
| Neural min-sum, paper structure, weights hard-wired | 4,203 | 1.21× | 0 | 27.7 MHz |
| Normalized min-sum, α in a register | 7,475 | 2.2× | 6 | 22.7 MHz |
| Neural min-sum, 110 weights in registers | 12,365 | 3.6× | 660 | 23.3 MHz |

- The RTL is generated from the same arithmetic rules as the fixed-point model and matches it **bit for bit**: 15,000 frames × 5 iterations at 2, 4 and 6 dB, zero mismatches (Yosys CXXRTL simulation; injected bugs are caught).
- **Hard-wired** (unrolled pipeline): the learned weights cost about 21% more logic, since constant multiplications are cheap.
- **Programmable** (folded engine, where weights change every iteration, or a retrainable design): every weight becomes a 6 × 6 multiplier, 3.6× the logic of normalized min-sum with a constant α, plus 660 weight bits per iteration. The baseline matters: against normalized min-sum with α also in a register (programmable versus programmable) it is 1.65×.
- Yosys `synth_xilinx -nodsp` for LUT counts; Fmax is post-route on a Lattice ECP5-85F (nextpnr), one register between the two half-iterations. This is a one-iteration prototype, not a complete or optimised decoder: the ratios are the point, not the absolute numbers.
- LUT counts (Xilinx) and Fmax (Lattice) come from different FPGA families, so the table above is not a throughput-per-area comparison. That comparison is below, on one device.

**Same device: Lattice ECP5-85F** (`rtl/seeds.py`: Yosys `synth_ecp5 -nodsp`, nextpnr-ecp5 place and route with seeds 1–3, the same two-stage wrapper for every design)

| Design (one iteration, BCH (15,11)) | LUT4 | Carry cells | Fmax, median of 3 seeds (range) | LUT4 vs NMS | Throughput per LUT4 vs NMS |
| --- | --- | --- | --- | --- | --- |
| Normalized min-sum, α hard-wired | 4,062 | 1,634 | 26.2 MHz (26.0–27.0) | 1.00× | 1.00× |
| Neural min-sum, weights hard-wired | 4,325 | 1,925 | 27.7 MHz (27.5–28.0) | 1.06× | 0.99× |
| Normalized min-sum, α in a register | 10,371 | 1,954 | 22.7 MHz (22.6–23.0) | 2.55× | 0.34× |
| Neural min-sum, 110 weights in registers | 15,149 | 3,404 | 23.3 MHz (23.2–23.7) | 3.73× | 0.24× |
| Learned 3-bit alphabet | 2,999 | 1,096 | 50.9 MHz (50.5–52.8) | 0.74× | 2.63× |

- Throughput per LUT4 is Fmax / LUT4, relative to hard-wired normalized min-sum; every design takes one codeword per clock per stage. Carry cells (CCU2C) are not in the LUT4 count. Energy per bit is not measured.
- The ratios differ by family: hard-wired neural min-sum costs 6% more LUT4 on ECP5 against 21% more LUTs on 7-series; with weights in registers it is 3.73× hard-wired normalized min-sum and 1.46× normalized min-sum with α in a register.


![BER curves](figures/ber_bch63.png)
![Bit-width sweep](figures/sweep_bch63.png)

## Learned 3-bit alphabet (finite-alphabet decoding)

Finite-alphabet and reconstruction–computation–quantisation (RCQ) decoding are established techniques for LDPC hardware (Balatsoukas-Stimming et al. 2015; Ghanaatian et al. 2018; Wang et al. 2023; Refs. 5, 7 and 8 below). They are not new here. What this repository adds is applying one to the paper's BCH codes and evaluating it with the same paired methodology, fixed-point model and RTL flow as the other decoders.

**Decoder** (`xp/exp3.py`, `fa_decode`). Messages are 3 bits: a sign and a 2-bit magnitude index, where index 0 means zero. Channel LLRs stay 6-bit with one fractional bit. In iteration t the bit node maps each incoming index k to a level r_t[k], adds the channel LLR and the other incoming messages, and requantises each extrinsic magnitude to an index with three thresholds th_t. The check node is min-sum directly on the indices: XOR of signs and a two-minimum search, which is exact for any increasing set of levels. That is 6 parameters per iteration, 30 in all; flooding schedule, 5 iterations, early termination on a zero syndrome.

**Training.** No gradients. Coordinate search over the 30 parameters, starting from the best uniform 3-bit normalized min-sum (α and step chosen on the same set): two passes, each parameter tried at ×0.7, 0.85, 0.93, 1.07, 1.18 and 1.4, levels and thresholds kept in increasing order, a change kept only if it lowers the objective. The objective is the sum of log10(bit errors) over a fixed search set of random codewords: 100,000 frames each at 5.5 and 6.5 dB for BCH (15,11), 30,000 each at 5.5 and 6.0 dB for BCH (63,45), noise seed 3. The search is checkpointed (`xp/res/*_exp3_progress.json`). One search run per code.

**Evaluation.** Fresh noise (seed 7, not the search set), random codewords, identical noise for every decoder, at least 500 frame errors per point (BCH (15,11): 4,000,000-frame cap). dB is read at BER 10⁻⁴ for BCH (15,11) and 10⁻³ for BCH (63,45), as elsewhere. Baselines: 6-bit normalized min-sum with the α used throughout (11/16 for BCH (15,11), 3/8 for BCH (63,45)) and uniform 3- and 4-bit normalized min-sum with α and step tuned on the search set.

| Decoder | BCH (15,11), Eb/N0 at BER 10⁻⁴ | BCH (63,45), Eb/N0 at BER 10⁻³ |
| --- | --- | --- |
| Normalized min-sum, 6-bit | 6.58 dB | 5.79 dB |
| Normalized min-sum, 4-bit uniform | 6.63 dB | 5.79 dB |
| Normalized min-sum, 3-bit uniform | does not reach 10⁻⁴ by 7 dB | 5.93 dB |
| Learned 3-bit alphabet | 6.50 dB | 5.64 dB |
| Learned 3-bit alphabet, levels on a ¼ grid (as in the RTL) | 6.52 dB | not run |

**Hardware** (BCH (15,11) only). `rtl/gen_fa.py` generates one iteration of a folded engine in which the iteration index selects the levels and thresholds (constants on a ¼ grid, `xp/res/bch15_exp3_qparams.json`); there are no multipliers. It matches the model bit for bit: 2,000 frames × 5 iterations at 2, 4 and 6 dB, zero mismatches (`rtl/verify_fa.json`). Against hard-wired 6-bit normalized min-sum on the same ECP5 device (table above): 26% fewer LUT4 and 1.9× the clock, median of 3 seeds. On Xilinx 7-series LUTs: 2,505 against 3,471 (28% fewer).

**Limits.** One search run per code with a fixed seed; BCH (63,45) is simulated, not synthesised; the hardware is the same one-iteration prototype as above.

## Setup

- Parity-check matrices from the channel-codes database the paper cites (`sim/hmat/`, BCH (63,45): 18 × 63, 432 edges).
- Flooding schedule, 5 iterations, early termination on a zero syndrome.
- Training as in the paper: all-zero codeword only, Eb/N0 from 1–6 dB, cross-entropy after every iteration (multiloss), RMSProp with learning rate 0.001, starting from plain BP. One difference: mini-batches of 600 (100 per SNR) instead of the paper's 120, so this is the paper's architecture with my training setup. One run per decoder, fixed seed.
- Testing on random codewords, with identical noise for every decoder (paired comparison, McNemar z on frame errors). On BCH (63,45) every point has at least 1,000 frame errors (minimum 1,002), so the frame cap never bound; on BCH (15,11) the 4-million-frame cap bound at 7 dB for the best decoders.
- Fixed point, bit-exact with the RTL: messages saturate symmetrically to ±(2^(b−1) − 1), rounding is half away from zero (both keep the decoder symmetric), weights are 6-bit on a 1/16 grid, and every accumulator has a specified width (products at b + 4 bits, sums 4 bits wider).

## Reproduce

Requires Python 3 with `numpy`, `torch` (CPU is enough) and `matplotlib`. All commands run from `sim/`; `CODE` selects the code (`bch15` or `bch63`).

```bash
cd sim
# Train the paper's exact weight structure (neural BP and neural min-sum)
CODE=bch63 python3 exact.py train bp 6000
CODE=bch63 python3 exact.py train ms 6000
# Paired BER/FER evaluation -> resx_bch63.json
CODE=bch63 python3 exact.py eval 4 5 5.5 6 6.5 7
# Bit-width sweep at 6 dB -> sweep_bch63.json
CODE=bch63 python3 sweep.py
# Figures
python3 plot.py && python3 plot_sweep.py
# RTL: generate, verify bit for bit against the model, synthesise
pip install yowasp-yosys yowasp-nextpnr-ecp5
cd rtl && python3 gen.py && python3 verify.py 5000 && python3 synth.py
# Same-device ECP5 check, 3 place-and-route seeds per design -> rtl/seeds_results.json
python3 seeds.py 3
cd ..
# Learned 3-bit alphabet: search, evaluation, 1/4-grid check (-> xp/res/<code>_exp3*.json)
cd xp
CODE=bch15 python3 exp3.py && CODE=bch63 python3 exp3.py
CODE=bch15 python3 fa_q.py
cd ../rtl
python3 gen_fa.py && python3 gen_fa.py verify 2000   # fa3.v, bit-exact check -> verify_fa.json
python3 synth.py fa3                                  # 7-series LUTs and ECP5 Fmax
```

`train.py` and `evaluate.py` are the earlier, simplified variant (one weight per edge, shared across iterations or per iteration); their results are in `results_*.json`. Trained weights and all raw results are included, so the figures can be regenerated without retraining.

| File | Contents |
| --- | --- |
| `core.py` | Codes, channel, BP / min-sum / normalized min-sum decoders, fixed-point quantisation, ML decoder for BCH (15,11) |
| `exact.py` | The paper's exact weight structure: training and paired evaluation |
| `sweep.py` | Bit-width sweep |
| `bch63.py` | BCH (63,45) construction (identical to the database matrix) |
| `rtl/gen.py` | Verilog generator for one BCH (15,11) iteration: normalized and neural min-sum, weights hard-wired or as inputs |
| `rtl/verify.py` | Bit-exact check of the RTL against `core.decode` / `exact.decode_x` (Yosys CXXRTL), 5 chained iterations |
| `rtl/synth.py` | Yosys (7-series LUTs) and nextpnr-ecp5 (Fmax) runs -> `synth_results.json` |
| `rtl/seeds.py` | Same-device ECP5 check: LUT4, carry cells and Fmax over several place-and-route seeds -> `seeds_results.json` |
| `xp/xp.py`, `xp/exp3.py`, `xp/fa_q.py` | Learned 3-bit alphabet: decoder, coordinate search, paired evaluation, ¼-grid check |
| `rtl/gen_fa.py` | Verilog generator and bit-exact check for the 3-bit alphabet (`fa3.v`) |
| `wx_*.json`, `w_*.json` | Trained weights |
| `resx_*.json`, `results_*.json`, `sweep_bch63.json`, `rtl/synth_results.json`, `rtl/verify.log` | Raw results |

## Presentation

`index.html` is a single self-contained file: open it in any browser, or use the GitHub Pages link above. Keys: ← → move, F fullscreen, T timer, P plays the cycle animation on slide 4, N/B step through the two-iteration example. 15 main slides (about 13:20 at 120 wpm (13:35 at 117): paper 8:21, hardware 4:12, conclusion 0:46) and 14 appendix slides for questions: the two-iteration example, the LLR derivation, an interactive channel-symmetry demo, why all-zero training is enough, multiloss vs last-iteration training, why the three limitations matter, unrolled vs folded with validation, the quantisation sweep, paired significance tests, RTL verification, the same-device ECP5 table, how the 3-bit alphabet was learned, pipelining and design-space exploration, and references.

## References

1. E. Nachmani, Y. Be'ery, D. Burshtein, "Learning to Decode Linear Codes Using Deep Learning," Allerton 2016. 
2. E. Nachmani, E. Marciano, L. Lugosch, W. J. Gross, D. Burshtein, Y. Be'ery, "Deep Learning Methods for Improved Decoding of Linear Codes," IEEE J. Sel. Topics Signal Process., 2018. 
3. L. Lugosch, W. J. Gross, "Neural Offset Min-Sum Decoding," IEEE ISIT 2017. 
4. M. Lian, F. Carpi, C. Häger, H. D. Pfister, "Learned Belief-Propagation Decoding with Simple Scaling and SNR Adaptation," IEEE ISIT 2019. 
5. L. Wang, C. Terrill, R. Wesel, D. Divsalar, "LDPC Decoding with Degree-Specific Neural Message Weights and RCQ Decoding," 2023. 
6. A. Buchberger, C. Häger, H. D. Pfister, L. Schmalen, A. Graell i Amat, "Pruning and Quantizing Neural Belief Propagation Decoders," IEEE J. Sel. Areas Commun., 39(7), 2021. 
7. A. Balatsoukas-Stimming, M. Meidlinger, R. Ghanaatian, G. Matz, A. Burg, "A Fully-Unrolled LDPC Decoder Based on Quantized Message Passing," IEEE SiPS 2015. 
8. R. Ghanaatian, A. Balatsoukas-Stimming, C. Müller, M. Meidlinger, G. Matz, A. Teman, A. Burg, "A 588-Gb/s LDPC Decoder Based on Finite-Alphabet Message Passing," IEEE Trans. VLSI Syst., 26(2), 2018. 
9. D. Zhang, J. Dai, K. Tan, K. Niu, M. Chen, H. V. Poor, S. Cui, "Neural Layered Min-Sum Decoding for Protograph LDPC Codes," IEEE ICASSP 2021. 
10. J. Dai, K. Tan, Z. Si, K. Niu, M. Chen, H. V. Poor, S. Cui, "Learning to Decode Protograph LDPC Codes," IEEE J. Sel. Areas Commun., 2021. 
11. D. Nonaca, J. Guichemerre, R. Wiesmayr, N. E. Tunali, C. Studer, "A 14 ns-Latency 9 Gb/s 0.44 mm² 62 pJ/b Short-Blocklength LDPC Decoder ASIC in 22FDX," preprint, 2025. 
12. Z. Zhang, L. Dolecek, B. Nikolić, V. Anantharam, M. Wainwright, "Investigation of Error Floors of Structured Low-Density Parity-Check Codes by Hardware Emulation," IEEE Globecom 2006. 
13. MathWorks, Wireless HDL Toolbox, "DVB-S2 LDPC Decoder" (normalized min-sum scaling factors 0.5 to 1 in steps of 0.0625). 
14. T. Richardson, R. Urbanke, *Modern Coding Theory*, Cambridge University Press, 2008.
15. Own simulation and RTL for this talk, December 2026: BCH (63,45) and BCH (15,11); BP, min-sum, normalized min-sum and learned weights, floating point and a bit-exact fixed-point model; RTL for one BCH (15,11) iteration verified against the model and synthesised with Yosys and nextpnr. github.com/Ali-Yazdanpanah/neural-bp-fixed-point
16. A. Balatsoukas-Stimming, C. Studer, "Deep Unfolding for Communications Systems: A Survey and Some New Directions," IEEE SiPS 2019.
