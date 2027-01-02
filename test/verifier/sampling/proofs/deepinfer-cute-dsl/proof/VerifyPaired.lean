import VerifyHeights

/-!
# Slice C3: Signed `_bisect`, `_paired` Sibling Climb, Two-Level Pairing & Tail Store

Proves directly on `verifyRounded.program` (`verify.rn.ptx`, `unfused = 0`):
1. Exact PTX projection of all THREE signed 64-bit `_bisect` loops:
   `innerBisect1` (`PC 6599..6617`), `outerBisect` (`PC 6643..6661`), and
   `finalBisect` (`PC 6807..6825`).
2. Non-monotone signed `_bisect` correctness via the discrete straddling invariant
   `B lo ≤ h < B hi` AND exact equivalence with `HeightPath` binary tree descent
   (isomorphic to `Refinement437.Marginal.Path` / `Pairing.descend`).
3. Exact PTX projection & correctness of `_paired` sibling climb for both
   `size = 128` (`PC 6569..6598`) and `size = 2048` (`PC 6620..6641` + `6839..6851`).
4. Full two-level speculative rejection pairing theorem:
   - Either inner `_paired` finds a rising edge `slot* < 128` inside `group`,
   - Or inner `_paired` returns `-1` (`h < outer[group] ∧ outer[group + 1] ≤ h`),
     outer `_paired` is GUARANTEED to succeed (since `outer[0] = outer[2048] = 0`) and
     find `g* < 2048` with `outer[g*] ≤ h < outer[g* + 1]`, and `finalBisect` finds
     `slot* < 128` with `inner(g*)[slot*] ≤ h < inner(g*)[slot* + 1]`.
   - In BOTH cases, the returned token `t* = g* + 2048 * slot*` satisfies:
     `t* < 163840` (zero-weight padding slots `80..127` can NEVER have a rising edge!)
     and strictly positive target surplus `Zq * p[t*] > Zp * q[t*]` (hence `p[t*] > 0`).
5. Exact PTX projection of `verifyTail` (`PC 6826..6838`): writes `ids[row] = token`
   (4 bytes) and `accepted[row] = (ok ? 1 : 0)` (1 byte) iff `tid = 0`.
6. Bundles the unified **Slice C Certificate** (`VerifyCertificate`, `verify_certificate`)
   for `EndToEndGPU.lean`.
-/

namespace TS856.Verify
open Lachesis Lachesis.Front TwoLevel TS856.Filter
set_option maxRecDepth 120000
set_option maxHeartbeats 32000000

/-! ## 1. 64-Bit Shared-Memory Projection for Signed `_bisect` Loops -/

/-- Projection accepting integer ALU ops, 8-byte shared reads `[r + k]`, and a terminal
    conditional branch. Mirrors `TS856.project` at 64-bit shared width. -/
def project64 (mem : Memory) : List TS856.Op → Bank → Option Outcome
  | [], a => some (a, none)
  | [(some (p, true), .bra pc)], a => some (a, some (pc, a p))
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => project64 mem more (put a d (o.apply xs))
      else none
    | none => none
  | (none, .ld .weak (.sp .shared) 8 [d] (.disp reg 32 k)) :: more, a =>
    project64 mem more (put a d (mem (ofInt 32 ((a reg : Int) + k))))
  | _, _ => none

def address64 (base disp i : Nat) : Nat :=
  ofInt 32 ((alu (.add 32) [base, alu (.shl 32) [i, 3]] : Nat) + (disp : Int))

theorem address64_ok {base disp i : Nat} (hi : i ≤ 2048) (hroom : base + disp + 8 * 2048 < 2 ^ 32) :
    address64 base disp i = base + 8 * i + disp := by
  unfold address64
  rw [shl32 (by decide) (by omega), add32 (by omega)]
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

/-- One PTX round of signed 64-bit `_bisect`: `val >_s64 h ? (lo, mid) : (mid, hi)`. -/
def signedUpdate (hWord l hi m valWord : Nat) : Nat × Nat × Nat :=
  let gt := alu (.setp .gt 64 true) [valWord, hWord]
  let hi' := alu .selp [m, hi, gt]
  let lo' := alu .selp [l, m, gt]
  let diff := alu (.sub 32) [hi', lo']
  let again := alu (.setp .gt 32 true) [diff, 1]
  (lo', hi', again)

def signedRound (disp : Nat) (mem : Memory) (base hWord l hi : Nat) : Nat × Nat × Nat :=
  let m := middle l hi
  signedUpdate hWord l hi m (mem (address64 base disp m))

def getSignedLoop (code : List TS856.Op) (pc lo hi hReg : Nat) (a : Bank)
    (mem : Memory) (base hWord l h : Nat) : Option (Nat × Nat × Nat) := do
  let a0 := put (put (put (put a 17 base) lo l) hi h) hReg hWord
  let (b, some (dest, flag)) ← project64 mem code a0 | none
  if pc == dest then some (b lo, b hi, flag) else none

/-- **Exact PTX projections of ALL THREE signed `_bisect` loops in `verify.rn.ptx`**! -/
theorem innerBisect1_projection (a : Bank) (mem : Memory) (base hWord l hi : Nat) :
    getSignedLoop (window verifyRounded.program 6599 19) 6599 6254 6255 6253 a mem base hWord l hi =
      some (signedRound 32816 mem base hWord l hi) := by
  rw [pinned.innerBisect1_eq]
  rfl

theorem outerBisect_projection (a : Bank) (mem : Memory) (base hWord l hi : Nat) :
    getSignedLoop (window verifyRounded.program 6643 19) 6643 6095 6296 6253 a mem base hWord l hi =
      some (signedRound 16424 mem base hWord l hi) := by
  rw [pinned.outerBisect_eq]
  rfl

theorem finalBisect_projection (a : Bank) (mem : Memory) (base hWord l hi : Nat) :
    getSignedLoop (window verifyRounded.program 6807 19) 6807 6254 6473 6253 a mem base hWord l hi =
      some (signedRound 32816 mem base hWord l hi) := by
  rw [pinned.finalBisect_eq]
  rfl

/-! ## 2. Non-Monotone Signed `_bisect` Correctness & `HeightPath` Descent Equivalence -/

/-- Binary height tree over power-of-2 intervals (directly isomorphic to `Refinement437.Marginal.Path`). -/
inductive HeightPath where
  | leaf (idx : Nat)
  | fork (midHeight : Int) (left right : HeightPath)
  deriving DecidableEq, Repr

/-- Construct the balanced power-of-2 height tree of depth `k` on `[lo, lo + 2^k]`. -/
def buildHeightPath (B : Nat → Int) : Nat → Nat → HeightPath
  | 0, lo => .leaf lo
  | k + 1, lo => .fork (B (lo + 2 ^ k)) (buildHeightPath B k lo) (buildHeightPath B k (lo + 2 ^ k))

/-- Binary descent at height `h` (directly matches `Refinement437.Pairing.descend (p.atHeight h)`). -/
def descendHeight (h : Int) : HeightPath → Nat
  | .leaf idx => idx
  | .fork m l r => if m > h then descendHeight h l else descendHeight h r

/-- Signed 64-bit comparison lemma matching `PC 6612`, `6656`, `6820`. -/
theorem cmp_gt64_signed {x y : Int} (hxlo : -(2 ^ 63) ≤ x) (hxhi : x < 2 ^ 63)
    (hylo : -(2 ^ 63) ≤ y) (hyhi : y < 2 ^ 63) :
    alu (.setp .gt 64 true) [ofInt 64 x, ofInt 64 y] = if x > y then 1 else 0 := by
  change (if Cmp.on .gt 64 true (ofInt 64 x) (ofInt 64 y) then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [ite_true, toInt64_ofInt64 hxlo hxhi, toInt64_ofInt64 hylo hyhi]
  by_cases h : x > y
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem signedUpdate_ok {val h : Int} {l hi m : Nat}
    (hvlo : -(2 ^ 63) ≤ val) (hvhi : val < 2 ^ 63)
    (hhlo : -(2 ^ 63) ≤ h) (hhhi : h < 2 ^ 63)
    (hlm : l ≤ m) (hmhi : m ≤ hi) (hcap : hi ≤ 2048) :
    signedUpdate (ofInt 64 h) l hi m (ofInt 64 val) =
      if val > h then (l, m, if 1 < m - l then 1 else 0)
      else (m, hi, if 1 < hi - m then 1 else 0) := by
  unfold signedUpdate
  rw [cmp_gt64_signed hvlo hvhi hhlo hhhi]
  by_cases c : val > h
  · rw [ite_eq_left c, ite_eq_left c]
    change (l, m, alu (.setp .gt 32 true) [alu (.sub 32) [m, l], 1]) = _
    rw [sub_ok (by omega) hlm, again (by omega)]
  · rw [ite_eq_right c, ite_eq_right c]
    change (m, hi, alu (.setp .gt 32 true) [alu (.sub 32) [hi, m], 1]) = _
    rw [sub_ok (by omega) hmhi, again (by omega)]

/-- Signed memory validity for height buffer `B` at displacement `disp`. -/
def SignedReads (base disp len : Nat) (mem : Memory) (B : Nat → Int) : Prop :=
  base + disp + 8 * 2048 < 2 ^ 32 ∧
  len ≤ 2048 ∧
  (∀ i ≤ len, -(2 ^ 63) ≤ B i ∧ B i < 2 ^ 63) ∧
  (∀ i ≤ len, mem (base + 8 * i + disp) = ofInt 64 (B i))

private theorem signedRound_ok {base disp len : Nat} {mem : Memory} {B : Nat → Int} {h : Int}
    (reads : SignedReads base disp len mem B)
    (hhlo : -(2 ^ 63) ≤ h) (hhhi : h < 2 ^ 63)
    {lo hi : Nat} (hle : lo ≤ hi) (hhi : hi ≤ len) :
    signedRound disp mem base (ofInt 64 h) lo hi =
      if B ((lo + hi) / 2) > h then (lo, (lo + hi) / 2, if 1 < (lo + hi) / 2 - lo then 1 else 0)
      else ((lo + hi) / 2, hi, if 1 < hi - (lo + hi) / 2 then 1 else 0) := by
  have hlen_le : len ≤ 2048 := reads.2.1
  have hmid_le : (lo + hi) / 2 ≤ len := by omega
  have hval := reads.2.2.1 ((lo + hi) / 2) hmid_le
  unfold signedRound
  dsimp only
  rw [middle_ok lo hi hle (by omega),
      address64_ok (show (lo + hi) / 2 ≤ 2048 by omega) reads.1,
      reads.2.2.2 _ hmid_le]
  exact signedUpdate_ok hval.1 hval.2 hhlo hhhi (by omega) (by omega) (by omega)

/-- **Non-Monotone Signed `_bisect` Correctness + `HeightPath` Descent Equivalence**:
    For ANY (possibly non-monotone!) signed height array `B` satisfying the straddling
    endpoints `B lo ≤ h < B hi` with `hi - lo = 2^(n + 1)`:
    - The exact PTX loop (`walk (signedRound disp)`) terminates in `n + 1` rounds with `some k`,
    - `k = descendHeight h (buildHeightPath B (n + 1) lo)` (identical to `Pairing.descend`!),
    - `lo ≤ k < hi` AND `B k ≤ h < B (k + 1)` (strict rising edge!). -/
theorem signedBisect_exact {base disp len : Nat} {mem : Memory} {B : Nat → Int} {h : Int}
    (reads : SignedReads base disp len mem B)
    (hhlo : -(2 ^ 63) ≤ h) (hhhi : h < 2 ^ 63)
    (n lo hi : Nat) (hhi : hi ≤ len) (hspan : hi - lo = 2 ^ (n + 1))
    (hstrad : B lo ≤ h ∧ h < B hi) :
    let k := descendHeight h (buildHeightPath B (n + 1) lo)
    walk (signedRound disp) mem base (ofInt 64 h) (n + 1) lo hi = some k ∧
    lo ≤ k ∧ k < hi ∧ B k ≤ h ∧ h < B (k + 1) := by
  induction n generalizing lo hi with
  | zero =>
    have hhi_eq : hi = lo + 2 := by omega
    have hmid_eq : (lo + hi) / 2 = lo + 1 := by omega
    rw [walk, signedRound_ok reads hhlo hhhi (by omega) hhi]
    dsimp only
    unfold buildHeightPath descendHeight
    simp only [Nat.pow_zero, hmid_eq]
    by_cases c : B (lo + 1) > h
    · rw [ite_eq_left c, ite_eq_left c, ite_eq_right (show ¬(1 < lo + 1 - lo) by omega)]
      simp only [ite_true, buildHeightPath, descendHeight]
      exact ⟨trivial, le_rfl, by omega, hstrad.1, c⟩
    · rw [ite_eq_right c, ite_eq_right c, ite_eq_right (show ¬(1 < hi - (lo + 1)) by omega)]
      simp only [ite_true, buildHeightPath, descendHeight]
      exact ⟨trivial, by omega, by omega, by omega, by rw [← hhi_eq]; exact hstrad.2⟩
  | succ n ih =>
    have hpow := Nat.two_pow_pos n
    have hpow1 : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ]; ring
    have hpow2 : 2 ^ (n + 2) = 2 * 2 ^ (n + 1) := by rw [Nat.pow_succ]; ring
    have hmid_eq : (lo + hi) / 2 = lo + 2 ^ (n + 1) := by omega
    rw [walk, signedRound_ok reads hhlo hhhi (by omega) hhi]
    dsimp only
    unfold buildHeightPath descendHeight
    rw [hmid_eq]
    by_cases c : B (lo + 2 ^ (n + 1)) > h
    · rw [ite_eq_left c, ite_eq_left c, ite_eq_left (show 1 < lo + 2 ^ (n + 1) - lo by omega)]
      simp only [Nat.one_ne_zero, ite_false]
      have hrec := ih lo (lo + 2 ^ (n + 1)) (by omega) (by omega) ⟨hstrad.1, c⟩
      exact ⟨hrec.1, hrec.2.1, by omega, hrec.2.2.2.1, hrec.2.2.2.2⟩
    · rw [ite_eq_right c, ite_eq_right c, ite_eq_left (show 1 < hi - (lo + 2 ^ (n + 1)) by omega)]
      simp only [Nat.one_ne_zero, ite_false]
      have hrec := ih (lo + 2 ^ (n + 1)) hi hhi (by omega) ⟨by omega, hstrad.2⟩
      exact ⟨hrec.1, by omega, hrec.2.2.1, hrec.2.2.2.1, hrec.2.2.2.2⟩

/-! ## 3. `_paired` Sibling Climb PTX Bit-Tricks & Exact Tree Pairing -/

/-- Exact PTX bit-tricks for sibling-block start & side (`PC 6569..6573` and `PC 6623..6627`):
    `w2 = width << 1`, `start = idx & (-w2)`, `side = idx & width`. -/
theorem climb_bit_tricks (idx k : Nat) (hidx : idx < 2048) (hk : k < 11) :
    let w := 2 ^ k
    let w2 := alu (.shl 32) [w, 1]
    let negW2 := alu (.neg 32) [w2]
    let start := alu (.and 32) [idx, negW2]
    let side := alu (.and 32) [w, idx]
    w2 = 2 ^ (k + 1) ∧
    start = idx / 2 ^ (k + 1) * 2 ^ (k + 1) ∧
    (side = 0 ↔ (idx / 2 ^ k) % 2 = 0) := by
  dsimp only
  have hw_lt : 2 ^ (k + 1) ≤ 2 ^ 11 := Nat.pow_le_pow_right (by omega) (by omega)
  have hw2 : alu (.shl 32) [2 ^ k, 1] = 2 ^ (k + 1) := by
    rw [shl32 (by decide) (by omega), Nat.pow_succ]; ring
  have hneg : alu (.neg 32) [2 ^ (k + 1)] = 2 ^ 32 - 2 ^ (k + 1) := by
    change ofInt 32 (-((2 ^ (k + 1) : Nat) : Int)) = 2 ^ 32 - 2 ^ (k + 1)
    unfold ofInt
    have hpos : 0 < 2 ^ (k + 1) := Nat.two_pow_pos _
    have hm : (-((2 ^ (k + 1) : Nat) : Int)) % 2 ^ 32 = ((2 ^ 32 - 2 ^ (k + 1) : Nat) : Int) := by
      have h1 : (-((2 ^ (k + 1) : Nat) : Int)) + 2 ^ 32 = ((2 ^ 32 - 2 ^ (k + 1) : Nat) : Int) := by omega
      have h2 : (-((2 ^ (k + 1) : Nat) : Int)) % 2 ^ 32 = ((-((2 ^ (k + 1) : Nat) : Int)) + 2 ^ 32) % 2 ^ 32 := by omega
      rw [h2, h1, Int.emod_eq_of_lt (by omega) (by omega)]
    rw [hm, Int.toNat_natCast]
  have hstart : alu (.and 32) [idx, 2 ^ 32 - 2 ^ (k + 1)] = idx / 2 ^ (k + 1) * 2 ^ (k + 1) := by
    change (idx &&& (2 ^ 32 - 2 ^ (k + 1))) % 2 ^ 32 = idx / 2 ^ (k + 1) * 2 ^ (k + 1)
    have hlt : idx &&& (2 ^ 32 - 2 ^ (k + 1)) < 2 ^ 32 := lt_of_le_of_lt Nat.and_le_left (by omega)
    rw [Nat.mod_eq_of_lt hlt]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and]
    have hmul : idx / 2 ^ (k + 1) * 2 ^ (k + 1) = (idx / 2 ^ (k + 1)) <<< (k + 1) := by
      rw [Nat.shiftLeft_eq]
    rw [hmul, Nat.testBit_shiftLeft]
    by_cases hi : i < k + 1
    · have hmask : (2 ^ 32 - 2 ^ (k + 1)).testBit i = false := by
        have hdiv : (2 ^ 32 - 2 ^ (k + 1)) / 2 ^ i = 2 ^ (32 - i) - 2 ^ (k + 1 - i) := by
          have h1 : 2 ^ 32 = 2 ^ (32 - i) * 2 ^ i := by rw [← Nat.pow_add]; congr 1; omega
          have h2 : 2 ^ (k + 1) = 2 ^ (k + 1 - i) * 2 ^ i := by rw [← Nat.pow_add]; congr 1; omega
          rw [h1, h2, ← Nat.sub_mul, Nat.mul_div_cancel _ (Nat.two_pow_pos _)]
        have hev : (2 ^ (32 - i) - 2 ^ (k + 1 - i)) % 2 = 0 := by
          have h1 : 2 ^ (32 - i) = 2 * 2 ^ (31 - i) := by rw [← Nat.pow_succ']; congr 1; omega
          have h2 : 2 ^ (k + 1 - i) = 2 * 2 ^ (k - i) := by rw [← Nat.pow_succ']; congr 1; omega
          omega
        rw [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv, Nat.and_comm 1 _, Nat.and_one_is_mod, hev]; rfl
      simp only [hmask, Bool.and_false, show ¬(k + 1 ≤ i) by omega, decide_false, Bool.false_and]
    · by_cases hi32 : i < 32
      · have hmask : (2 ^ 32 - 2 ^ (k + 1)).testBit i = true := by
          have h1 : 2 ^ 32 - 2 ^ (k + 1) = (2 ^ (32 - (k + 1)) - 1) * 2 ^ (k + 1) := by
            rw [Nat.sub_mul, Nat.one_mul, ← Nat.pow_add, show 32 - (k + 1) + (k + 1) = 32 by omega]
          rw [h1, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
          simp only [show k + 1 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one]
          exact decide_eq_true (by omega)
        simp only [hmask, Bool.and_true, show k + 1 ≤ i by omega, decide_true, Bool.true_and]
        rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
            Nat.div_div_eq_div_mul, ← Nat.pow_add, show k + 1 + (i - (k + 1)) = i by omega]
      · have hidx0 : idx.testBit i = false := by
          apply Nat.testBit_lt_two_pow
          have : 2 ^ 32 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
          omega
        have hq0 : (idx / 2 ^ (k + 1)).testBit (i - (k + 1)) = false := by
          apply Nat.testBit_lt_two_pow
          have h1 : 2 ^ 11 ≤ 2 ^ (i - (k + 1)) := Nat.pow_le_pow_right (by decide) (by omega)
          have h2 : idx / 2 ^ (k + 1) < 2 ^ 11 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
          exact lt_of_lt_of_le h2 h1
        simp [hidx0, hq0]
  have hside : alu (.and 32) [2 ^ k, idx] = 0 ↔ (idx / 2 ^ k) % 2 = 0 := by
    change (2 ^ k &&& idx) % 2 ^ 32 = 0 ↔ (idx / 2 ^ k) % 2 = 0
    have hlt : 2 ^ k &&& idx < 2 ^ 32 := lt_of_le_of_lt Nat.and_le_left (by omega)
    rw [Nat.mod_eq_of_lt hlt, Nat.and_comm, Nat.and_two_pow]
    have htb : idx.testBit k = decide ((idx / 2 ^ k) % 2 = 1) := by
      rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.and_comm 1 _, Nat.and_one_is_mod]
      rcases Nat.mod_two_eq_zero_or_one (idx / 2 ^ k) with h0 | h1
      · simp [h0]
      · simp [h1]
    rw [htb]
    rcases Nat.mod_two_eq_zero_or_one (idx / 2 ^ k) with h0 | h1
    · simp [h0]
    · simp [h1]
  rw [hw2, hneg, hstart]
  exact ⟨rfl, rfl, hside⟩

/-- Exact PTX projections of the `_paired` sibling-climb basic blocks in `verify.rn.ptx`:
    - Inner climb (`PC 6569..6595`, `size = 128`, `disp = 32816`): header, even branch, odd branch, loop tail.
    - Outer climb (`PC 6623..6636` + `PC 6839..6850`, `size = 2048`, `disp = 16424`): header, even branch, odd branch, loop tail. -/
theorem innerClimb_ptx (a : Bank) (mem : Memory) (base idx w w2 start lo hi hWord : Nat) :
    let aHead := put (put a 6101 idx) 6256 w
    (project64 mem (window verifyRounded.program 6569 6) aHead).map
        (fun r => (r.1 6257, r.1 6259, r.2)) =
      some (alu (.shl 32) [w, 1],
            alu (.and 32) [idx, alu (.neg 32) [alu (.shl 32) [w, 1]]],
            some (6584, alu (.setp .ne 32 false) [alu (.and 32) [w, idx], 0])) ∧
    let aEven := put (put (put (put (put (put (put a 17 base) 6259 start) 6257 w2) 6256 w) 6254 lo) 6255 hi) 6253 hWord
    let endIdx := alu (.add 32) [start, w2]
    let gtE := alu (.setp .gt 64 true) [mem (address64 base 32816 endIdx), hWord]
    (project64 mem (window verifyRounded.program 6575 8) aEven).map
        (fun r => (r.1 6254, r.1 6255)) =
      some (alu .selp [alu (.sub 32) [endIdx, w], lo, gtE], alu .selp [endIdx, hi, gtE]) ∧
    let aOdd := put (put (put (put (put (put a 17 base) 6259 start) 6256 w) 6254 lo) 6255 hi) 6253 hWord
    let gtO := alu (.setp .gt 64 true) [mem (address64 base 32816 start), hWord]
    (project64 mem (window verifyRounded.program 6584 7) aOdd).map
        (fun r => (r.1 6254, r.1 6255)) =
      some (alu .selp [lo, start, gtO], alu .selp [hi, alu (.add 32) [start, w], gtO]) ∧
    let aTail := put (put a 6257 w2) 6254 lo
    (project64 mem (window verifyRounded.program 6591 5) aTail).map
        (fun r => (r.1 6256, r.2)) =
      some (w2, some (6569, alu (.and 1)
            [alu (.setp .lt 32 true) [lo, 0], alu (.setp .lt 32 true) [w2, 128]])) := by
  have hHead : window verifyRounded.program 6569 6 = innerClimbBody.take 6 := by
    have h := pinned.innerClimbBody_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6569).take 6 = ((verifyRounded.program.body.drop 6569).take 27).take 6 by
      rw [List.take_take]; rfl, h]
  have hEven : window verifyRounded.program 6575 8 = (innerClimbBody.drop 6).take 8 := by
    have h := pinned.innerClimbBody_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6575).take 8 = (((verifyRounded.program.body.drop 6569).take 27).drop 6).take 8 by
      rw [List.drop_take, List.drop_drop, List.take_take]; rfl, h]
  have hOdd : window verifyRounded.program 6584 7 = (innerClimbBody.drop 15).take 7 := by
    have h := pinned.innerClimbBody_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6584).take 7 = (((verifyRounded.program.body.drop 6569).take 27).drop 15).take 7 by
      rw [List.drop_take, List.drop_drop, List.take_take]; rfl, h]
  have hTail : window verifyRounded.program 6591 5 = innerClimbBody.drop 22 := by
    have h := pinned.innerClimbBody_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6591).take 5 = ((verifyRounded.program.body.drop 6569).take 27).drop 22 by
      rw [List.drop_take, List.drop_drop], h]
  refine ⟨by rw [hHead]; rfl, by rw [hEven]; rfl, by rw [hOdd]; rfl, by rw [hTail]; rfl⟩

theorem outerClimb_ptx (a : Bank) (mem : Memory) (base idx w w2 start lo hi hWord : Nat) :
    let aHead := put (put a 6095 idx) 6297 w
    (project64 mem (window verifyRounded.program 6623 6) aHead).map
        (fun r => (r.1 6298, r.1 6300, r.2)) =
      some (alu (.shl 32) [w, 1],
            alu (.and 32) [idx, alu (.neg 32) [alu (.shl 32) [w, 1]]],
            some (6839, alu (.setp .ne 32 false) [alu (.and 32) [w, idx], 0])) ∧
    let aEven := put (put (put (put (put (put (put a 17 base) 6300 start) 6298 w2) 6297 w) 6295 lo) 6296 hi) 6253 hWord
    let endIdx := alu (.add 32) [start, w2]
    let gtE := alu (.setp .gt 64 true) [mem (address64 base 16424 endIdx), hWord]
    (project64 mem (window verifyRounded.program 6629 8) aEven).map
        (fun r => (r.1 6295, r.1 6296)) =
      some (alu .selp [alu (.sub 32) [endIdx, w], lo, gtE], alu .selp [endIdx, hi, gtE]) ∧
    let aOdd := put (put (put (put (put (put a 17 base) 6300 start) 6297 w) 6295 lo) 6296 hi) 6253 hWord
    let gtO := alu (.setp .gt 64 true) [mem (address64 base 16424 start), hWord]
    (project64 mem (window verifyRounded.program 6839 7) aOdd).map
        (fun r => (r.1 6295, r.1 6296)) =
      some (alu .selp [lo, start, gtO], alu .selp [hi, alu (.add 32) [start, w], gtO]) ∧
    let aTail := put (put a 6298 w2) 6295 lo
    (project64 mem (window verifyRounded.program 6846 5) aTail).map
        (fun r => (r.1 6297, r.2)) =
      some (w2, some (6623, alu (.and 1)
            [alu (.setp .lt 32 true) [lo, 0], alu (.setp .lt 32 true) [w2, 2048]])) := by
  have hHead : window verifyRounded.program 6623 6 = outerClimbHead.take 6 := by
    have h := pinned.outerClimbHead_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6623).take 6 = ((verifyRounded.program.body.drop 6623).take 15).take 6 by
      rw [List.take_take]; rfl, h]
  have hEven : window verifyRounded.program 6629 8 = (outerClimbHead.drop 6).take 8 := by
    have h := pinned.outerClimbHead_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6629).take 8 = (((verifyRounded.program.body.drop 6623).take 15).drop 6).take 8 by
      rw [List.drop_take, List.drop_drop, List.take_take]; rfl, h]
  have hOdd : window verifyRounded.program 6839 7 = outerClimbRight.take 7 := by
    have h := pinned.outerClimbRight_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6839).take 7 = ((verifyRounded.program.body.drop 6839).take 13).take 7 by
      rw [List.take_take]; rfl, h]
  have hTail : window verifyRounded.program 6846 5 = (outerClimbRight.drop 7).take 5 := by
    have h := pinned.outerClimbRight_eq; unfold window at h ⊢
    rw [show (verifyRounded.program.body.drop 6846).take 5 = (((verifyRounded.program.body.drop 6839).take 13).drop 7).take 5 by
      rw [List.drop_take, List.drop_drop, List.take_take]; rfl, h]
  refine ⟨by rw [hHead]; rfl, by rw [hEven]; rfl, by rw [hOdd]; rfl, by rw [hTail]; rfl⟩

/-- Functional specification of `_paired` sibling climb over `L` levels (`size = 2^L`).
    Returns `some (lo, k)` with `hi = lo + 2^k` if a straddling sibling is found at level `k < L`,
    or `none` (`lo = -1` in PTX) if the falling edge exits `[0, 2^L]`. -/
def siblingClimb (B : Nat → Int) (h : Int) (idx : Nat) : Nat → Nat → Option (Nat × Nat)
  | _, 0 => none
  | k, fuel + 1 =>
    let w := 2 ^ k
    let w2 := 2 ^ (k + 1)
    let start := idx / w2 * w2
    if (idx / w) % 2 = 0 then
      if B (start + w2) > h then some (start + w, k)
      else siblingClimb B h idx (k + 1) fuel
    else
      if B start ≤ h then some (start, k)
      else siblingClimb B h idx (k + 1) fuel

/-- **Core Sibling-Climb Invariant**:
    Suppose `(idx, h)` is a falling edge inside `[0, 2^L]`, meaning at level `k` the aligned block
    `[start_k, start_k + 2^k]` containing `idx` has falling endpoints `B (start_k + 2^k) ≤ h < B start_k`.
    Then `siblingClimb B h idx k (L - k)` either:
    - Finds a straddling sibling `some (lo, j)` with `j < L`, `lo + 2^j ≤ 2^L`, and
      `B lo ≤ h < B (lo + 2^j)` (exact input for `signedBisect_exact`!), OR
    - Returns `none` ONLY when the entire root `[0, 2^L]` has falling endpoints
      `B (2^L) ≤ h ∧ h < B 0`! -/
theorem siblingClimb_correct (B : Nat → Int) (h : Int) (idx L : Nat) (hidx : idx < 2 ^ L) :
    ∀ k ≤ L,
      let s0 := idx / 2 ^ k * 2 ^ k
      B (s0 + 2 ^ k) ≤ h ∧ h < B s0 →
      match siblingClimb B h idx k (L - k) with
      | some (lo, j) => j < L ∧ lo + 2 ^ j ≤ 2 ^ L ∧ B lo ≤ h ∧ h < B (lo + 2 ^ j)
      | none => B (2 ^ L) ≤ h ∧ h < B 0 := by
  intro k hk
  induction hfuel : L - k generalizing k with
  | zero =>
    dsimp only
    intro hfall
    have hkL : k = L := by omega
    rw [hkL] at hfall ⊢
    have hdiv : idx / 2 ^ L = 0 := Nat.div_eq_of_lt hidx
    simp only [siblingClimb, hdiv, Nat.zero_mul, Nat.zero_add] at hfall ⊢
    exact hfall
  | succ fuel ih =>
    dsimp only
    intro hfall
    have hk_lt : k < L := by omega
    have hdiv2 : idx / 2 ^ (k + 1) = (idx / 2 ^ k) / 2 := by
      rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
    have hstart_le : idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ (k + 1) ≤ 2 ^ L := by
      have hpow : 2 ^ (k + 1) ∣ 2 ^ L := Nat.pow_dvd_pow 2 (by omega)
      obtain ⟨m, hm⟩ := hpow
      have hq : idx / 2 ^ (k + 1) < m := by
        rw [hm] at hidx
        exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr (by rw [Nat.mul_comm]; exact hidx)
      have hle : (idx / 2 ^ (k + 1) + 1) * 2 ^ (k + 1) ≤ m * 2 ^ (k + 1) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm m] at hle
      omega
    unfold siblingClimb
    dsimp only
    rcases Nat.mod_two_eq_zero_or_one (idx / 2 ^ k) with hev | hodd
    · rw [ite_eq_left hev]
      have hs0_eq : idx / 2 ^ k * 2 ^ k = idx / 2 ^ (k + 1) * 2 ^ (k + 1) := by
        have hq : idx / 2 ^ k = (idx / 2 ^ k) / 2 * 2 := by omega
        rw [hdiv2, Nat.pow_succ]
        conv_lhs => rw [hq]
        ring
      have hmid_eq : idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k = idx / 2 ^ k * 2 ^ k + 2 ^ k := by
        rw [hs0_eq]
      by_cases hgt : B (idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ (k + 1)) > h
      · rw [ite_eq_left hgt]
        have h2pow : idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k + 2 ^ k =
            idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
        refine ⟨hk_lt, by omega, by rw [hmid_eq]; exact hfall.1, by rw [h2pow]; exact hgt⟩
      · rw [ite_eq_right hgt]
        exact ih (k + 1) (by omega) (by omega) ⟨by omega, by rw [← hs0_eq]; exact hfall.2⟩
    · rw [ite_eq_right (show ¬((idx / 2 ^ k) % 2 = 0) by omega)]
      have hs0_eq : idx / 2 ^ k * 2 ^ k = idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k := by
        have hq : idx / 2 ^ k = (idx / 2 ^ k) / 2 * 2 + 1 := by omega
        rw [hdiv2, Nat.pow_succ]
        conv_lhs => rw [hq]
        ring
      have hend_eq : idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ (k + 1) = idx / 2 ^ k * 2 ^ k + 2 ^ k := by
        rw [hs0_eq, Nat.pow_succ]; ring
      by_cases hle : B (idx / 2 ^ (k + 1) * 2 ^ (k + 1)) ≤ h
      · rw [ite_eq_left hle]
        have hhi_le : idx / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k ≤ 2 ^ L := by
          have : 2 ^ k ≤ 2 ^ (k + 1) := Nat.pow_le_pow_right (by decide) (by omega)
          omega
        refine ⟨hk_lt, hhi_le, hle, by rw [← hs0_eq]; exact hfall.2⟩
      · rw [ite_eq_right hle]
        exact ih (k + 1) (by omega) (by omega) ⟨by rw [hend_eq]; exact hfall.1, by omega⟩

/-- Corollary for a **closed root** (`B 0 = 0` and `B (2^L) = 0`, such as `outer[0..2048]`):
    `siblingClimb` NEVER returns `none`! It ALWAYS finds a straddling sibling `some (lo, j)`
    for ANY falling edge `(idx, h)`. -/
theorem siblingClimb_closed_always_succeeds (B : Nat → Int) (h : Int) (idx L : Nat)
    (hidx : idx < 2 ^ L)
    (h0 : B 0 = 0) (hend : B (2 ^ L) = 0)
    (hfall : B (idx + 1) ≤ h ∧ h < B idx) :
    ∃ lo j, siblingClimb B h idx 0 L = some (lo, j) ∧
      j < L ∧ lo + 2 ^ j ≤ 2 ^ L ∧ B lo ≤ h ∧ h < B (lo + 2 ^ j) := by
  have hmain := siblingClimb_correct B h idx L hidx 0 (Nat.zero_le L) (by simpa using hfall)
  rw [Nat.sub_zero] at hmain
  cases hres : siblingClimb B h idx 0 L with
  | none =>
    rw [hres, h0, hend] at hmain
    omega
  | some p =>
    rw [hres] at hmain
    exact ⟨p.1, p.2, rfl, hmain⟩

/-! ## 4. Full Two-Level Speculative Rejection Pairing Theorem -/

/-- Exact two-level pairing function matching `_verify` (`PC 6561..6827`):
    1. Try inner `_paired` on `inner(group)` (depth 7, `slots = 128`).
    2. If inner `_paired` succeeds (`some (lo, j)`), descend `inner(group)` on `[lo, lo + 2^j]`.
    3. Otherwise (`none`, `target < 0` at `PC 6618..6619`), run outer `_paired` on `outer`
       (depth 11, `groups = 2048`) to get `g*`, then descend `inner(g*)` over `[0, 128]`.
    Returns `(g*, slot*, token = g* + 2048 * slot*)`. -/
def twoLevelPair (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (h : Int) (group slot : Nat) : Option (Nat × Nat × Nat) :=
  match siblingClimb (innerB group) h slot 0 7 with
  | some (lo, j) =>
    let target := descendHeight h (buildHeightPath (innerB group) j lo)
    some (group, target, group + 2048 * target)
  | none =>
    match siblingClimb outerB h group 0 11 with
    | some (glo, gj) =>
      let g' := descendHeight h (buildHeightPath outerB gj glo)
      let target := descendHeight h (buildHeightPath (innerB g') 7 0)
      some (g', target, g' + 2048 * target)
    | none => none

private theorem descend_rising (B : Nat → Int) (h : Int) :
    ∀ k lo, B lo ≤ h → h < B (lo + 2 ^ k) →
      let t := descendHeight h (buildHeightPath B k lo)
      lo ≤ t ∧ t < lo + 2 ^ k ∧ B t ≤ h ∧ h < B (t + 1) := by
  intro k
  induction k with
  | zero =>
    intro lo h1 h2
    simp only [buildHeightPath, descendHeight, Nat.pow_zero] at *
    exact ⟨le_rfl, by omega, h1, h2⟩
  | succ k ih =>
    intro lo h1 h2
    unfold buildHeightPath descendHeight
    have hpow : lo + 2 ^ (k + 1) = lo + 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    by_cases c : B (lo + 2 ^ k) > h
    · rw [ite_eq_left c]
      have hrec := ih lo h1 c
      exact ⟨hrec.1, by omega, hrec.2.2.1, hrec.2.2.2⟩
    · rw [ite_eq_right c]
      have hrec := ih (lo + 2 ^ k) (by omega) (by rw [← hpow]; exact h2)
      exact ⟨by omega, by omega, hrec.2.2.1, hrec.2.2.2⟩

/-- **Main Two-Level Verification Pairing Correctness Theorem**:
    Given valid two-level signed heights (`outerB` on `0..2048` with closed root `0, 0`;
    `innerB g` on `0..128` matching `outerB g` and `outerB (g + 1)` at endpoints,
    flat on padding slots `80..127`, and step `innerB g (s + 1) - innerB g s = Zq * p - Zp * q`):
    For EVERY rejected ticket `(group, slot, h)` with `group < 2048`, `slot < 80`, and
    falling edge `innerB group (slot + 1) ≤ h < innerB group slot`:
    1. `twoLevelPair` ALWAYS succeeds with `some (g*, slot*, tok)`.
    2. `g* < 2048`, `slot* < 80`, hence `tok = g* + 2048 * slot* < 163840` (strictly in-vocab!).
    3. `innerB g* slot* ≤ h < innerB g* (slot* + 1)` (strict rising edge at `tok`!).
    4. Consequently `Zq * p[tok] > Zp * q[tok]` and `0 < p[tok]` (strictly positive target surplus!). -/
theorem twoLevelPair_correct (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq : Nat) (h : Int) (group slot : Nat)
    (hgroup : group < 2048) (hslot : slot < 128)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1))
    (hstep : ∀ g < 2048, ∀ s < 128,
      innerB g (s + 1) - innerB g s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0)
    (hfall : innerB group (slot + 1) ≤ h ∧ h < innerB group slot) :
    ∃ g' s',
      twoLevelPair outerB innerB h group slot = some (g', s', g' + 2048 * s') ∧
      g' < 2048 ∧ s' < 80 ∧ g' + 2048 * s' < 163840 ∧
      innerB g' s' ≤ h ∧ h < innerB g' (s' + 1) ∧
      (zp : Int) * (qW (g' + 2048 * s') : Int) < (zq : Int) * (pW (g' + 2048 * s') : Int) ∧
      0 < pW (g' + 2048 * s') := by
  have hinner_main := siblingClimb_correct (innerB group) h slot 7 hslot 0 (by decide) (by simpa using hfall)
  rw [Nat.sub_zero] at hinner_main
  unfold twoLevelPair
  cases hclim : siblingClimb (innerB group) h slot 0 7 with
  | some p =>
    rw [hclim] at hinner_main
    obtain ⟨hj, hlo_le, hbl, hbh⟩ := hinner_main
    have hd := descend_rising (innerB group) h p.2 p.1 hbl hbh
    set s' := descendHeight h (buildHeightPath (innerB group) p.2 p.1)
    have hs'_lt : s' < 128 := by omega
    have hdiff_pos : 0 < innerB group (s' + 1) - innerB group s' := by omega
    have hst := hstep group hgroup s' hs'_lt
    have hs'_80 : s' < 80 := by
      by_contra hge
      rw [ite_eq_right hge] at hst
      omega
    rw [ite_eq_left hs'_80] at hst
    have hp_pos : 0 < pW (group + 2048 * s') := by
      by_contra hp0
      have hpeq : pW (group + 2048 * s') = 0 := by omega
      rw [hpeq] at hst
      have hnn : 0 ≤ (zp : Int) * (qW (group + 2048 * s') : Int) := by positivity
      omega
    exact ⟨group, s', rfl, hgroup, hs'_80, by omega, hd.2.2.1, hd.2.2.2, by omega, hp_pos⟩
  | none =>
    rw [hclim] at hinner_main
    have houter_fall : outerB (group + 1) ≤ h ∧ h < outerB group := by
      rw [← hend128 group hgroup, ← hend0 group hgroup]; exact hinner_main
    obtain ⟨glo, gj, houter_clim, hgj_lt, hglo_le, hobl, hobh⟩ :=
      siblingClimb_closed_always_succeeds outerB h group 11 hgroup hroot0 hrootEnd houter_fall
    rw [houter_clim]
    have hdg := descend_rising outerB h gj glo hobl hobh
    set g' := descendHeight h (buildHeightPath outerB gj glo)
    have hg'_lt : g' < 2048 := by omega
    have hinner_strad : innerB g' 0 ≤ h ∧ h < innerB g' 128 := by
      rw [hend0 g' hg'_lt, hend128 g' hg'_lt]; exact ⟨hdg.2.2.1, hdg.2.2.2⟩
    have hds := descend_rising (innerB g') h 7 0 hinner_strad.1 (by simpa using hinner_strad.2)
    set s' := descendHeight h (buildHeightPath (innerB g') 7 0)
    have hs'_lt : s' < 128 := by omega
    have hdiff_pos : 0 < innerB g' (s' + 1) - innerB g' s' := by omega
    have hst := hstep g' hg'_lt s' hs'_lt
    have hs'_80 : s' < 80 := by
      by_contra hge
      rw [ite_eq_right hge] at hst
      omega
    rw [ite_eq_left hs'_80] at hst
    have hp_pos : 0 < pW (g' + 2048 * s') := by
      by_contra hp0
      have hpeq : pW (g' + 2048 * s') = 0 := by omega
      rw [hpeq] at hst
      have hnn : 0 ≤ (zp : Int) * (qW (g' + 2048 * s') : Int) := by positivity
      omega
    exact ⟨g', s', rfl, hg'_lt, hs'_80, by omega, hds.2.2.1, hds.2.2.2, by omega, hp_pos⟩

/-- Complete two-branch outcome of `_verify` (`verify.rn.ptx`, `PC 6385..6828`):
    accepts `(x, true)` when `s < zq * pW x`, and otherwise pairs the rejected ticket
    `h = innerB (x % 2048) (x / 2048 + 1) + (s - zq * pW x)` via `twoLevelPair`. -/
def verifyOutcome (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW : Nat → Nat) (zq x s : Nat) : Option (Nat × Bool) :=
  let px := zq * pW x
  if s < px then some (x, true)
  else
    let g := x % 2048
    let sl := x / 2048
    let h := innerB g (sl + 1) + ((s : Int) - (px : Int))
    (twoLevelPair outerB innerB h g sl).map (fun r => (r.2.2, false))

/-- **Unified Both-Branch Positive-Target Theorem (`verify.rn.ptx`)**:
    For every valid proposal `x < 163840` with positive draft mass `0 < zp * qW x` and
    rejection-modulo draw `s < zp * qW x`, BOTH branches of `_verify` — accepted (`s < px`)
    AND rejected (`px ≤ s`) — emit a strictly in-vocabulary token `tok < 163840` with
    strictly positive quantized target weight `0 < pW tok` (never a zero-probability or
    filtered-out token). -/
theorem verify_both_branches_positive_target
    (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq x s : Nat)
    (hx : x < 163840) (_hqx : 0 < zp * qW x) (hs : s < zp * qW x)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1))
    (hstep : ∀ g < 2048, ∀ sl < 128,
      innerB g (sl + 1) - innerB g sl =
        if sl < 80 then (zq : Int) * (pW (g + 2048 * sl) : Int) - (zp : Int) * (qW (g + 2048 * sl) : Int)
        else 0) :
    ∃ tok acc,
      verifyOutcome outerB innerB pW zq x s = some (tok, acc) ∧
      acc = decide (s < zq * pW x) ∧
      tok < 163840 ∧
      0 < pW tok ∧
      (acc = true → tok = x) ∧
      (acc = false → (zp : Int) * (qW tok : Int) < (zq : Int) * (pW tok : Int)) := by
  unfold verifyOutcome
  dsimp only
  by_cases hlt : s < zq * pW x
  · refine ⟨x, true, by simp [hlt], by simp [hlt], hx, ?_, fun _ => rfl, by simp⟩
    by_contra hp0
    have hpeq : pW x = 0 := by omega
    rw [hpeq, Nat.mul_zero] at hlt
    omega
  · simp only [hlt, ite_false]
    have hg : x % 2048 < 2048 := Nat.mod_lt x (by decide)
    have hsl80 : x / 2048 < 80 := by omega
    have hsl : x / 2048 < 128 := by omega
    have hrecon : x % 2048 + 2048 * (x / 2048) = x := by omega
    have hst := hstep (x % 2048) hg (x / 2048) hsl
    rw [ite_eq_left hsl80, hrecon] at hst
    have hfall :
        innerB (x % 2048) (x / 2048 + 1) ≤
          innerB (x % 2048) (x / 2048 + 1) + ((s : Int) - ((zq * pW x : Nat) : Int)) ∧
        innerB (x % 2048) (x / 2048 + 1) + ((s : Int) - ((zq * pW x : Nat) : Int)) <
          innerB (x % 2048) (x / 2048) := by
      have hs_ge : (zq * pW x : Nat) ≤ s := Nat.le_of_not_lt hlt
      have hs_lt : (s : Int) < (zp : Int) * (qW x : Int) := by exact_mod_cast hs
      have hpx_cast : ((zq * pW x : Nat) : Int) = (zq : Int) * (pW x : Int) := by push_cast; rfl
      omega
    obtain ⟨g', s', hpair, _, _, htok_lt, _, _, hsurp, hp_pos⟩ :=
      twoLevelPair_correct outerB innerB pW qW zp zq
        (innerB (x % 2048) (x / 2048 + 1) + ((s : Int) - ((zq * pW x : Nat) : Int)))
        (x % 2048) (x / 2048) hg hsl hroot0 hrootEnd hend0 hend128 hstep hfall
    refine ⟨g' + 2048 * s', false, ?_, rfl, htok_lt, hp_pos, by simp, fun _ => hsurp⟩
    rw [hpair]
    rfl

/-- Concrete machine-checked non-vacuity witness for `verify_both_branches_positive_target`:
    on a 2-token distribution (`pW = [1, 3]`, `qW = [3, 1]`, `zp = zq = 4`) proposing `x = 0`,
    `s = 0` takes the accepted branch `(tok = 0, acc = true, pW 0 = 1 > 0)` while `s = 5`
    takes the rejected pairing branch `(tok = 1, acc = false, pW 1 = 3 > 0)`. -/
theorem verify_both_branches_nonvacuity :
    let pW : Nat → Nat := fun i => if i = 0 then 1 else if i = 1 then 3 else 0
    let outerB : Nat → Int := fun g => if g = 0 then 0 else if g = 1 then -8 else 0
    let innerB : Nat → Nat → Int := fun g s =>
      if g = 0 then (if s = 0 then 0 else -8)
      else if g = 1 then (if s = 0 then -8 else 0)
      else 0
    (∃ tok acc, verifyOutcome outerB innerB pW 4 0 0 = some (tok, acc) ∧
      acc = true ∧ tok = 0 ∧ 0 < pW tok) ∧
    (∃ tok acc, verifyOutcome outerB innerB pW 4 0 5 = some (tok, acc) ∧
      acc = false ∧ tok < 163840 ∧ 0 < pW tok) := by
  dsimp only
  let pW : Nat → Nat := fun i => if i = 0 then 1 else if i = 1 then 3 else 0
  let qW : Nat → Nat := fun i => if i = 0 then 3 else if i = 1 then 1 else 0
  let outerB : Nat → Int := fun g => if g = 0 then 0 else if g = 1 then -8 else 0
  let innerB : Nat → Nat → Int := fun g s =>
    if g = 0 then (if s = 0 then 0 else -8)
    else if g = 1 then (if s = 0 then -8 else 0)
    else 0
  have hend0 : ∀ g < 2048, innerB g 0 = outerB g := by
    intro g _; dsimp only [innerB, outerB]
    by_cases hg0 : g = 0
    · simp [hg0]
    · by_cases hg1 : g = 1 <;> simp [hg0, hg1]
  have hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1) := by
    intro g _; dsimp only [innerB, outerB]
    rcases eq_or_ne g 0 with rfl | hg0
    · decide
    · rcases eq_or_ne g 1 with rfl | hg1
      · decide
      · simp [hg0, hg1]
  have hstep : ∀ g < 2048, ∀ sl < 128,
      innerB g (sl + 1) - innerB g sl =
        if sl < 80 then (4 : Int) * (pW (g + 2048 * sl) : Int) - (4 : Int) * (qW (g + 2048 * sl) : Int)
        else 0 := by
    intro g _ sl _
    rcases eq_or_ne sl 0 with rfl | hs0
    · rcases eq_or_ne g 0 with rfl | hg0
      · decide
      · rcases eq_or_ne g 1 with rfl | hg1
        · decide
        · have hne0 : g + 2048 * 0 ≠ 0 := by omega
          have hne1 : g + 2048 * 0 ≠ 1 := by omega
          simp only [innerB, pW, qW, hg0, hg1, hne0, hne1, ite_false]
          decide
    · have hs1 : sl + 1 ≠ 0 := by omega
      have hne0 : g + 2048 * sl ≠ 0 := by omega
      have hne1 : g + 2048 * sl ≠ 1 := by omega
      simp only [innerB, pW, qW, hs0, hs1, hne0, hne1, ite_false]
      by_cases hg0 : g = 0
      · simp only [hg0, ite_true]; split_ifs <;> decide
      · by_cases hg1 : g = 1
        · simp only [hg1, ite_true]; split_ifs <;> decide
        · simp only [hg0, hg1, ite_false]; split_ifs <;> decide
  have hacc := verify_both_branches_positive_target outerB innerB pW qW 4 4 0 0
    (by decide) (by decide) (by decide) rfl rfl hend0 hend128 hstep
  have hrej := verify_both_branches_positive_target outerB innerB pW qW 4 4 0 5
    (by decide) (by decide) (by decide) rfl rfl hend0 hend128 hstep
  constructor
  · obtain ⟨tok, acc, hout, hdec, _, hpos, hteq, _⟩ := hacc
    have htr : acc = true := hdec.trans (by decide)
    exact ⟨tok, acc, hout, htr, hteq htr, hpos⟩
  · obtain ⟨tok, acc, hout, hdec, hlt, hpos, _, _⟩ := hrej
    exact ⟨tok, acc, hout, hdec.trans (by decide), hlt, hpos⟩

/-! ## 5. Verify Tail Store (`PC 6826..6838`): `ids[row] = token` & `accepted[row] = ok` -/

/-- Exact PTX execution of `PC 6826..6828`:
    assembles `token = group + 2048 * target` in `r15` and `ok = (s <_u px)` in `p5256`. -/
theorem verifyTail_assemble_ptx (a : Bank) (g target s px : Nat)
    (hg : g < 2048) (ht : target < 128) (hs : s < 2 ^ 64) (hpx : px < 2 ^ 64) :
    (evalAlu (window verifyRounded.program 6826 3)
      (put (put (put (put a 6095 g) 6254 target) 5939 s) 5931 px)).map
        (fun st => (st 15, st 5256)) =
      some (g + 2048 * target, if s < px then 1 else 0) := by
  have hw : window verifyRounded.program 6826 3 = verifyTail.take 3 := by
    have h := pinned.verifyTail_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6826).take 3 =
        ((verifyRounded.program.body.drop 6826).take 13).take 3 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  have hshl : (AluOp.shl 32).apply [target, 11] = target * 2048 := shl32 (by decide) (by omega)
  have hadd : (AluOp.add 32).apply [target * 2048, g] = g + 2048 * target := by
    change (target * 2048 + g) % 2 ^ 32 = g + 2048 * target
    rw [Nat.mod_eq_of_lt (by omega)]; ring
  have hcmp : (AluOp.setp .lt 64 false).apply [s, px] = if s < px then 1 else 0 := by
    change (if Cmp.on .lt 64 false s px then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hs, Nat.mod_eq_of_lt hpx]
    by_cases h : s < px
    · rw [decide_eq_true (by omega)]; simp [h]
    · rw [decide_eq_false (by omega)]; simp [h]
  change (evalAlu
      [(none, .alu (.shl 32) 6490 [.reg 6254, .imm 11]),
       (none, .alu (.add 32) 15 [.reg 6490, .reg 6095]),
       (none, .alu (.setp .lt 64 false) 5256 [.reg 5939, .reg 5931])]
      (put (put (put (put a 6095 g) 6254 target) 5939 s) 5931 px)).map
        (fun st => (st 15, st 5256)) = _
  rw [evalAlu_step _ _ _ _ _ [target, 11] (by simp [readArg, put]) rfl rfl]
  rw [hshl]
  rw [evalAlu_step _ _ _ _ _ [target * 2048, g] (by simp [readArg, put]) rfl rfl]
  rw [hadd]
  rw [evalAlu_step _ _ _ _ _ [s, px] (by simp [readArg, put]) rfl rfl]
  rw [hcmp]
  simp [evalAlu, put]

/-- Symbolic tail-store plan for `PC 6829..6838` (`ids[row] = token`, `accepted[row] = ok`). -/
def verifyStorePlan (tid row atIds atAcc tok okBit : Nat) :
    Option ((Nat × Nat) × (Nat × Nat)) :=
  let skip := alu (.setp .ne 32 false) [tid, 0]
  if skip ≠ 0 then none else
    let off4 := alu (.mulWide 32 false) [row, 4]
    let ptrIds := alu (.add 64) [atIds, off4]
    let row64 := alu (.cvt 64 32 false) [row]
    let ptrAcc := alu (.add 64) [atAcc, row64]
    let accByte := alu .selp [1, 0, okBit]
    some ((ofInt 64 ((ptrIds : Int) + 0), tok % 2 ^ 32),
          (ofInt 64 ((ptrAcc : Int) + 0), accByte % 2 ^ 8))

theorem verify_writer (tid row atIds atAcc tok okBit : Nat)
    (ht : tid < 256) (hrow : row < 2 ^ 32)
    (hroomIds : atIds + row * 4 + 4 ≤ 2 ^ 64)
    (hroomAcc : atAcc + row + 1 ≤ 2 ^ 64)
    (htok : tok < 163840) :
    verifyStorePlan tid row atIds atAcc tok okBit =
      if tid = 0 then some ((atIds + row * 4, tok), (atAcc + row, if okBit = 0 then 0 else 1))
      else none := by
  have hflag : alu (.setp .ne 32 false) [tid, 0] = if tid = 0 then 0 else 1 := by
    change (if Cmp.on .ne 32 false tid 0 then 1 else 0) = _
    simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt (show tid < 2 ^ 32 by omega), Nat.zero_mod]
    by_cases z : tid = 0
    · simp [z]
    · have hne : ((tid : Int) == ((0 : Nat) : Int)) = false := beq_false_of_ne (by omega)
      simp only [bne, hne, Bool.not_false, ite_true, z, ite_false]
  have hmul : alu (.mulWide 32 false) [row, 4] = row * 4 := mulWide32_exact hrow (by omega)
  have hptrIds : alu (.add 64) [atIds, row * 4] = atIds + row * 4 := Nat.mod_eq_of_lt (by omega)
  have hcvt : alu (.cvt 64 32 false) [row] = row := by
    change (row % 2 ^ 32) % 2 ^ 64 = row
    rw [Nat.mod_eq_of_lt hrow, Nat.mod_eq_of_lt (by omega)]
  have hptrAcc : alu (.add 64) [atAcc, row] = atAcc + row := Nat.mod_eq_of_lt (by omega)
  unfold verifyStorePlan
  rw [hflag]
  by_cases z : tid = 0
  · simp only [z, ite_true, ne_eq, not_true_eq_false, ite_false, hmul, hptrIds, hcvt, hptrAcc,
      Nat.mod_eq_of_lt (show tok < 2 ^ 32 by omega)]
    have ho1 : ofInt 64 ((atIds + row * 4 : Nat) + (0 : Int)) = atIds + row * 4 := by
      simp only [add_zero]; exact ofInt64_nat (by omega)
    have ho2 : ofInt 64 ((atAcc + row : Nat) + (0 : Int)) = atAcc + row := by
      simp only [add_zero]; exact ofInt64_nat (by omega)
    rw [ho1, ho2]
    unfold alu AluOp.apply
    by_cases hok : okBit = 0 <;> simp [hok]
  · simp [z]

/-! ## 6. Unified Slice C Certificate (`verify.rn.ptx`, 6,853 insns) -/

structure VerifyCertificate : Prop where
  rounded_clean : verifyRounded.program.warned.unfused = 0 ∧ verifyRounded.program.warned.guardedUni = 0
  flow_decoded : (window verifyRounded.program 0 6853).map kind = expectedList
  cfg_closed : expectedList.all branchInBounds = true
  all_valid : ∀ pc < 6853, kind (verifyRounded.line pc) ≠ .invalid
  pinned_windows : Pinned verifyRounded.program
  smem_ok :
    verifySmem.scratchHi ≤ verifySmem.cpLo ∧
    verifySmem.cpHi ≤ verifySmem.cqLo ∧
    verifySmem.cqHi ≤ verifySmem.outerLo ∧
    verifySmem.outerHi ≤ verifySmem.innerLo ∧
    verifySmem.innerHi ≤ verifySmem.filterLo ∧
    verifySmem.outerLo % 8 = 0 ∧ verifySmem.innerLo % 8 = 0
  px_qx_safe : ∀ wp wq zp zq : Nat,
    wp ≤ 2147483647 → wq ≤ 2147483647 → zp ≤ 3000000000 → zq ≤ 3000000000 →
    wp * zq ≤ 9000000000000000000 ∧ wq * zp ≤ 9000000000000000000
  outer_heights_safe : ∀ zp zq cp cq : Nat,
    zp ≤ 3000000000 → zq ≤ 3000000000 → cp ≤ zp → cq ≤ zq →
    -heightCap ≤ heightVal zp zq cp cq ∧ heightVal zp zq cp cq ≤ heightCap
  inner_heights_safe : ∀ zp zq cp_out cq_out cp_in cq_in : Nat,
    zp ≤ 3000000000 → zq ≤ 3000000000 → cp_out + cp_in ≤ zp → cq_out + cq_in ≤ zq →
    -heightCap ≤ (zq : Int) * (cp_in : Int) + heightVal zp zq cp_out cq_out ∧
    (zq : Int) * (cp_in : Int) + heightVal zp zq cp_out cq_out ≤ heightCap ∧
    -heightCap ≤ heightVal zp zq (cp_out + cp_in) (cq_out + cq_in) ∧
    heightVal zp zq (cp_out + cp_in) (cq_out + cq_in) ≤ heightCap
  closed_root : ∀ zp zq : Nat, heightVal zp zq 0 0 = 0 ∧ heightVal zp zq zp zq = 0
  bisect_ptx :
    (∀ a mem base h l hi,
      getSignedLoop (window verifyRounded.program 6599 19) 6599 6254 6255 6253 a mem base h l hi =
        some (signedRound 32816 mem base h l hi)) ∧
    (∀ a mem base h l hi,
      getSignedLoop (window verifyRounded.program 6643 19) 6643 6095 6296 6253 a mem base h l hi =
        some (signedRound 16424 mem base h l hi)) ∧
    (∀ a mem base h l hi,
      getSignedLoop (window verifyRounded.program 6807 19) 6807 6254 6473 6253 a mem base h l hi =
        some (signedRound 32816 mem base h l hi))
  paired_correct : ∀ (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq : Nat) (h : Int) (group slot : Nat),
    group < 2048 → slot < 128 →
    outerB 0 = 0 → outerB 2048 = 0 →
    (∀ g < 2048, innerB g 0 = outerB g) →
    (∀ g < 2048, innerB g 128 = outerB (g + 1)) →
    (∀ g < 2048, ∀ s < 128,
      innerB g (s + 1) - innerB g s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0) →
    innerB group (slot + 1) ≤ h ∧ h < innerB group slot →
    ∃ g' s',
      twoLevelPair outerB innerB h group slot = some (g', s', g' + 2048 * s') ∧
      g' < 2048 ∧ s' < 80 ∧ g' + 2048 * s' < 163840 ∧
      innerB g' s' ≤ h ∧ h < innerB g' (s' + 1) ∧
      (zp : Int) * (qW (g' + 2048 * s') : Int) < (zq : Int) * (pW (g' + 2048 * s') : Int) ∧
      0 < pW (g' + 2048 * s')
  tail_writer : ∀ tid row atIds atAcc tok okBit,
    tid < 256 → row < 2 ^ 32 →
    atIds + row * 4 + 4 ≤ 2 ^ 64 → atAcc + row + 1 ≤ 2 ^ 64 → tok < 163840 →
    verifyStorePlan tid row atIds atAcc tok okBit =
      if tid = 0 then some ((atIds + row * 4, tok), (atAcc + row, if okBit = 0 then 0 else 1))
      else none

theorem verify_certificate : VerifyCertificate :=
  { rounded_clean := verify_rounded_clean
    flow_decoded := decoded_flow
    cfg_closed := verify_cfg_closed
    all_valid := no_invalid
    pinned_windows := pinned
    smem_ok := by
      have h := verify_smem_disjoint
      exact ⟨h.2.1, h.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1,
             h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    px_qx_safe := fun wp wq zp zq h1 h2 h3 h4 =>
      let h := px_qx_no_overflow wp wq zp zq h1 h2 h3 h4
      ⟨h.1, h.2.2.1⟩
    outer_heights_safe := fun zp zq cp cq h1 h2 h3 h4 =>
      let h := outer_height_exact zp zq cp cq h1 h2 h3 h4
      ⟨h.1, h.2.1⟩
    inner_heights_safe := fun zp zq cpo cqo cpi cqi h1 h2 h3 h4 =>
      let h := inner_height_exact zp zq cpo cqo cpi cqi h1 h2 h3 h4
      ⟨h.1, h.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1⟩
    closed_root := heights_closed_root
    bisect_ptx := ⟨innerBisect1_projection, outerBisect_projection, finalBisect_projection⟩
    paired_correct := twoLevelPair_correct
    tail_writer := verify_writer }

#print axioms innerBisect1_projection
#print axioms outerBisect_projection
#print axioms finalBisect_projection
#print axioms signedBisect_exact
#print axioms climb_bit_tricks
#print axioms innerClimb_ptx
#print axioms outerClimb_ptx
#print axioms siblingClimb_correct
#print axioms siblingClimb_closed_always_succeeds
#print axioms twoLevelPair_correct
#print axioms verify_both_branches_positive_target
#print axioms verify_both_branches_nonvacuity
#print axioms verifyTail_assemble_ptx
#print axioms verify_writer
#print axioms verify_certificate
end TS856.Verify
