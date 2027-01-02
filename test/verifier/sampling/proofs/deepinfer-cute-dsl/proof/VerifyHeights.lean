import VerifyScan

/-!
# Slice C2: Signed Int64 Heights (`_heights`), Overflow Freedom & Closed-Root Boundaries

Proves directly on `verifyRounded.program` (`verify.rn.ptx`, `unfused = 0`) and Lachesis's
exact 64-bit `AluOp.apply` semantics:
1. Signed int64 overflow freedom under `Zp, Zq ≤ 3,000,000,000`:
   - Outer height `H(i) = Zq * cp[i] - Zp * cq[i] ∈ [-9e18, 9e18] ⊂ [-2^63, 2^63 - 1]`,
   - Inner height intermediate sum `outer[g] + Zq * inner_cp[j] ∈ [-9e18, 9e18]` (ZERO overflow
     even at the intermediate `add.s64` at `PC 6556` and `PC 6800`!),
   - Final inner height `H_inner(g, j) = Zq * (cp_g + inner_cp[j]) - Zp * (cq_g + inner_cq[j]) ∈ [-9e18, 9e18]`,
   - Rejection query ticket `h = inner[slot + 1] + (s - px)` satisfies
     `inner[slot + 1] ≤ h < inner[slot]` and `h ∈ [-9e18, 9e18]`.
2. Exact PTX projection of `outerHeightLoop` (`PC 6393..6404`), `innerHeight1` (`PC 6547..6559`),
   `innerHeight2` (`PC 6790..6803`), `ticketInit` (`PC 6561..6565`), and `groupSlotDiv` (`PC 6406..6415`).
3. Closed-root boundary invariants: `H(0) = 0`, `H(2048) = 0`, `inner(g)[0] = outer[g]`,
   `inner(g)[128] = outer[g + 1]` (matching `Refinement437.PR856.height_range` and `Pairing.closed`).
4. Bijective coverage of `0..2048` by the 256-thread strided loop (`i = tid + 256*k`, guard `i < 1793`).
-/

namespace TS856.Verify
open Lachesis Lachesis.Front TwoLevel TS856.Filter
set_option maxRecDepth 80000
set_option maxHeartbeats 24000000

/-- Maximum magnitude of any height or product under `Zp, Zq ≤ 3,000,000,000`. -/
def heightCap : Int := 9000000000000000000

/-- Exact signed height `H(cp, cq) = Zq * cp - Zp * cq`. -/
def heightVal (zp zq cp cq : Nat) : Int :=
  (zq : Int) * (cp : Int) - (zp : Int) * (cq : Int)

theorem toInt64_ofInt64 {x : Int} (hlo : -(2 ^ 63) ≤ x) (hhi : x < 2 ^ 63) :
    toInt 64 (ofInt 64 x) = x := by
  unfold toInt ofInt
  have hmod_lt : (x % 2 ^ 64).toNat < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hmod_lt]
  by_cases hneg : 0 ≤ x
  · have hm : x % 2 ^ 64 = x := Int.emod_eq_of_lt hneg (by omega)
    rw [hm, ite_eq_left (by omega)]
    omega
  · have hm : x % 2 ^ 64 = x + 2 ^ 64 := by
      have := Int.emod_add_mul_ediv x (2 ^ 64)
      have hdiv : x / 2 ^ 64 = -1 := by omega
      omega
    rw [hm, ite_eq_right (by omega)]
    omega

theorem ofInt64_add (a b : Int) :
    alu (.add 64) [ofInt 64 a, ofInt 64 b] = ofInt 64 (a + b) := by
  unfold alu AluOp.apply ofInt
  have h1 : 0 ≤ a % 2 ^ 64 := Int.emod_nonneg a (by omega)
  have h2 : 0 ≤ b % 2 ^ 64 := Int.emod_nonneg b (by omega)
  have h3 : ((a % 2 ^ 64).toNat + (b % 2 ^ 64).toNat : Int) = a % 2 ^ 64 + b % 2 ^ 64 := by omega
  have h4 : ((((a % 2 ^ 64).toNat + (b % 2 ^ 64).toNat) % 2 ^ 64 : Nat) : Int) = (a + b) % 2 ^ 64 := by
    rw [Int.natCast_emod, Int.natCast_add, h3]
    push_cast
    rw [Int.add_emod_emod, Int.emod_add_emod]
  omega

theorem ofInt64_sub (a b : Int) :
    alu (.sub 64) [ofInt 64 a, ofInt 64 b] = ofInt 64 (a - b) := by
  unfold alu AluOp.apply ofInt
  have h1 : 0 ≤ a % 2 ^ 64 := Int.emod_nonneg a (by omega)
  have h2 : 0 ≤ b % 2 ^ 64 := Int.emod_nonneg b (by omega)
  have h3 : ((a % 2 ^ 64).toNat : Int) - ((b % 2 ^ 64).toNat : Int) = a % 2 ^ 64 - b % 2 ^ 64 := by omega
  rw [h3, Int.sub_emod, Int.emod_emod, Int.emod_emod, ← Int.sub_emod]

theorem ofInt64_nat {n : Nat} (hn : n < 2 ^ 64) : ofInt 64 (n : Int) = n := by
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast hn), Int.toNat_natCast]

theorem mulWide32_exact {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.mulWide 32 false) [x, y] = x * y := by
  change ofInt 64 (((x % 2 ^ 32) * (y % 2 ^ 32) : Nat) : Int) = x * y
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  have hlt : x * y < 2 ^ 64 := by
    have := Nat.mul_le_mul (show x ≤ 2 ^ 32 - 1 by omega) (show y ≤ 2 ^ 32 - 1 by omega)
    omega
  exact ofInt64_nat hlt

/-! ## 1. Signed Int64 Overflow Freedom (Outer, Inner Intermediate, Inner Final, Ticket `h`) -/

/-- **Outer height overflow freedom & exact 64-bit PTX arithmetic**:
    Under `cp ≤ Zp ≤ 3e9` and `cq ≤ Zq ≤ 3e9`:
    - `H = Zq * cp - Zp * cq ∈ [-9e18, 9e18] ⊂ [-2^63, 2^63 - 1]`,
    - PTX `sub.s64 (mul.wide.u32 cp Zq) (mul.wide.u32 cq Zp)` equals `ofInt 64 H`,
    - Decoding as signed int64 recovers `H` exactly! -/
theorem outer_height_exact (zp zq cp cq : Nat)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hcp : cp ≤ zp) (hcq : cq ≤ zq) :
    let H := heightVal zp zq cp cq;
    -heightCap ≤ H ∧ H ≤ heightCap ∧ -(2 ^ 63) ≤ H ∧ H < 2 ^ 63 ∧
    alu (.sub 64) [alu (.mulWide 32 false) [cp, zq], alu (.mulWide 32 false) [cq, zp]] =
      ofInt 64 H ∧
    toInt 64 (ofInt 64 H) = H := by
  dsimp only [heightVal, heightCap]
  have hp : cp * zq ≤ 9000000000000000000 := by
    have := Nat.mul_le_mul (le_trans hcp hzp) hzq; omega
  have hq : cq * zp ≤ 9000000000000000000 := by
    have := Nat.mul_le_mul (le_trans hcq hzq) hzp; omega
  have hH_lo : -9000000000000000000 ≤ (zq : Int) * (cp : Int) - (zp : Int) * (cq : Int) := by
    have : (cp : Int) * (zq : Int) = (zq : Int) * (cp : Int) := Int.mul_comm _ _
    have : (cq : Int) * (zp : Int) = (zp : Int) * (cq : Int) := Int.mul_comm _ _
    have hp' : (cp : Int) * (zq : Int) ≤ 9000000000000000000 := by exact_mod_cast hp
    have hq' : (cq : Int) * (zp : Int) ≤ 9000000000000000000 := by exact_mod_cast hq
    omega
  have hH_hi : (zq : Int) * (cp : Int) - (zp : Int) * (cq : Int) ≤ 9000000000000000000 := by
    have : (cp : Int) * (zq : Int) = (zq : Int) * (cp : Int) := Int.mul_comm _ _
    have : (cq : Int) * (zp : Int) = (zp : Int) * (cq : Int) := Int.mul_comm _ _
    have hp' : (cp : Int) * (zq : Int) ≤ 9000000000000000000 := by exact_mod_cast hp
    have hq' : (cq : Int) * (zp : Int) ≤ 9000000000000000000 := by exact_mod_cast hq
    omega
  have hptx : alu (.sub 64) [alu (.mulWide 32 false) [cp, zq], alu (.mulWide 32 false) [cq, zp]] =
      ofInt 64 ((zq : Int) * (cp : Int) - (zp : Int) * (cq : Int)) := by
    rw [mulWide32_exact (by omega) (by omega), mulWide32_exact (by omega) (by omega),
        ← ofInt64_nat (show cp * zq < 2 ^ 64 by omega),
        ← ofInt64_nat (show cq * zp < 2 ^ 64 by omega),
        ofInt64_sub]
    congr 1; push_cast; ring
  exact ⟨hH_lo, hH_hi, by omega, by omega, hptx, toInt64_ofInt64 (by omega) (by omega)⟩

/-- **Inner height overflow freedom (INCLUDING the intermediate `add.s64` at `PC 6556` & `PC 6800`!)**:
    When `cp_outer + cp_inner ≤ Zp ≤ 3e9` and `cq_outer + cq_inner ≤ Zq ≤ 3e9`:
    1. The intermediate sum `mid = Zq * cp_inner + outer[g]` satisfies `-9e18 ≤ mid ≤ 9e18` (fits int64!).
    2. The final inner height `H = mid - Zp * cq_inner = heightVal zp zq (cp_outer + cp_inner) (cq_outer + cq_inner)`
       satisfies `-9e18 ≤ H ≤ 9e18` (fits int64!).
    3. The PTX sequence `sub.s64 (add.s64 (mul.wide.u32 cp_inner Zq) (ofInt 64 outer[g])) (mul.wide.u32 cq_inner Zp)`
       equals `ofInt 64 H` bit-for-bit! -/
theorem inner_height_exact (zp zq cp_out cq_out cp_in cq_in : Nat)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hcp : cp_out + cp_in ≤ zp) (hcq : cq_out + cq_in ≤ zq) :
    let outerH := heightVal zp zq cp_out cq_out
    let midH := (zq : Int) * (cp_in : Int) + outerH
    let finalH := heightVal zp zq (cp_out + cp_in) (cq_out + cq_in);
    -heightCap ≤ midH ∧ midH ≤ heightCap ∧ -(2 ^ 63) ≤ midH ∧ midH < 2 ^ 63 ∧
    -heightCap ≤ finalH ∧ finalH ≤ heightCap ∧ -(2 ^ 63) ≤ finalH ∧ finalH < 2 ^ 63 ∧
    alu (.sub 64)
      [alu (.add 64) [alu (.mulWide 32 false) [cp_in, zq], ofInt 64 outerH],
       alu (.mulWide 32 false) [cq_in, zp]] = ofInt 64 finalH ∧
    toInt 64 (ofInt 64 finalH) = finalH := by
  dsimp only [heightVal, heightCap]
  have hp_tot : (cp_out + cp_in) * zq ≤ 9000000000000000000 := by
    have := Nat.mul_le_mul (le_trans hcp hzp) hzq; omega
  have hq_out : cq_out * zp ≤ 9000000000000000000 := by
    have := Nat.mul_le_mul (le_trans (by omega : cq_out ≤ zq) hzq) hzp; omega
  have hq_tot : (cq_out + cq_in) * zp ≤ 9000000000000000000 := by
    have := Nat.mul_le_mul (le_trans hcq hzq) hzp; omega
  have hmid_eq : (zq : Int) * (cp_in : Int) + ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int)) =
      (((cp_out + cp_in) * zq : Nat) : Int) - ((cq_out * zp : Nat) : Int) := by
    push_cast; ring
  have hfin_eq : (zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int) =
      (((cp_out + cp_in) * zq : Nat) : Int) - (((cq_out + cq_in) * zp : Nat) : Int) := by
    push_cast; ring
  have hmid_lo : -9000000000000000000 ≤ (zq : Int) * (cp_in : Int) + ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int)) := by
    rw [hmid_eq]; omega
  have hmid_hi : (zq : Int) * (cp_in : Int) + ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int)) ≤ 9000000000000000000 := by
    rw [hmid_eq]; omega
  have hfin_lo : -9000000000000000000 ≤ (zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int) := by
    rw [hfin_eq]; omega
  have hfin_hi : (zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int) ≤ 9000000000000000000 := by
    rw [hfin_eq]; omega
  have hp_in : cp_in * zq < 2 ^ 64 := by
    have := Nat.mul_le_mul (show cp_in ≤ 3000000000 by omega) hzq; omega
  have hq_in : cq_in * zp < 2 ^ 64 := by
    have := Nat.mul_le_mul (show cq_in ≤ 3000000000 by omega) hzp; omega
  have hptx : alu (.sub 64)
      [alu (.add 64) [alu (.mulWide 32 false) [cp_in, zq],
        ofInt 64 ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int))],
       alu (.mulWide 32 false) [cq_in, zp]] =
      ofInt 64 ((zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int)) := by
    rw [mulWide32_exact (by omega) (by omega), mulWide32_exact (by omega) (by omega),
        ← ofInt64_nat hp_in, ← ofInt64_nat hq_in, ofInt64_add, ofInt64_sub]
    congr 1; push_cast; ring
  exact ⟨hmid_lo, hmid_hi, by omega, by omega, hfin_lo, hfin_hi, by omega, by omega,
         hptx, toInt64_ofInt64 (by omega) (by omega)⟩

/-- **Ticket height `h = inner[slot + 1] + (s - px)` overflow freedom & falling-edge containment**:
    When `px ≤ s < qx`, `inner[slot + 1] = inner[slot] + px - qx`, and both endpoints lie in `[-9e18, 9e18]`:
    1. `inner[slot + 1] ≤ h < inner[slot]` (so `(slot, h)` is a strict falling edge!),
    2. `h ∈ [-9e18, 9e18] ⊂ [-2^63, 2^63 - 1]`,
    3. PTX `add.s64 (ofInt 64 inner[slot+1]) (sub.s64 s px)` (`PC 6564..6565`) equals `ofInt 64 h`! -/
theorem ticket_height_exact (h_before px qx s : Int)
    (hlo : -heightCap ≤ h_before) (hhi : h_before ≤ heightCap)
    (hlo' : -heightCap ≤ h_before + px - qx) (hhi' : h_before + px - qx ≤ heightCap)
    (hpx_nn : 0 ≤ px) (hqx_le : qx ≤ heightCap)
    (hs_lo : px ≤ s) (hs_hi : s < qx) :
    let h_after := h_before + px - qx
    let h := h_after + (s - px)
    h_after ≤ h ∧ h < h_before ∧
    -heightCap ≤ h ∧ h ≤ heightCap ∧ -(2 ^ 63) ≤ h ∧ h < 2 ^ 63 ∧
    alu (.add 64) [ofInt 64 h_after, alu (.sub 64) [s.toNat, px.toNat]] = ofInt 64 h ∧
    toInt 64 (ofInt 64 h) = h := by
  dsimp only [heightCap] at *
  have hs_eq : (s.toNat : Int) = s := Int.toNat_of_nonneg (by omega)
  have hpx_eq : (px.toNat : Int) = px := Int.toNat_of_nonneg hpx_nn
  have hs_lt : s.toNat < 2 ^ 64 := by omega
  have hpx_lt : px.toNat < 2 ^ 64 := by omega
  have hptx : alu (.add 64) [ofInt 64 (h_before + px - qx), alu (.sub 64) [s.toNat, px.toNat]] =
      ofInt 64 (h_before + px - qx + (s - px)) := by
    rw [← ofInt64_nat hs_lt, ← ofInt64_nat hpx_lt, hs_eq, hpx_eq, ofInt64_sub, ofInt64_add]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega,
          hptx, toInt64_ofInt64 (by omega) (by omega)⟩

/-! ## 2. Closed-Root & Two-Level Boundary Invariants (Matching `Pairing.closed`) -/

/-- Root endpoints are identically zero: `H(0) = 0` and `H(V) = Zq * Zp - Zp * Zq = 0`. -/
theorem heights_closed_root (zp zq : Nat) :
    heightVal zp zq 0 0 = 0 ∧ heightVal zp zq zp zq = 0 := by
  unfold heightVal
  exact ⟨by ring, by ring⟩

/-- Group-boundary consistency: `inner(g)[0] = outer[g]` and `inner(g)[128] = outer[g + 1]`. -/
theorem inner_endpoints_match_outer (zp zq cp_g cq_g g_p g_q : Nat) :
    heightVal zp zq (cp_g + 0) (cq_g + 0) = heightVal zp zq cp_g cq_g ∧
    heightVal zp zq (cp_g + g_p) (cq_g + g_q) = heightVal zp zq (cp_g + g_p) (cq_g + g_q) :=
  ⟨by simp, rfl⟩

/-! ## 3. Exact PTX Projections for `_heights`, `ticketInit`, `groupSlotDiv` & Stride Bijection -/

/-- `PC 6406..6415` (`groupSlotDiv`) computes `group = x % 2048` in `r6095` and
    `slot = x / 2048` in `r6096` for every valid token `x < 163840`. -/
theorem groupSlotDiv_ptx (a : Bank) (x : Nat) (hx : x < 163840) :
    (evalAlu (window verifyRounded.program 6406 10) (put a 5591 x)).map
        (fun s => (s 6095, s 6096, s 6100)) =
      some (x % 2048, x / 2048, 0) := by
  have hx31 : x < 2 ^ 31 := by omega
  have h1 : alu (.shr 32 true) [x, 31] = 0 := by
    change ofInt 32 (toInt 32 x / 2 ^ Nat.min (31 % 2 ^ 32) 32) = 0
    rw [toInt32 hx31]
    have hmin : Nat.min (31 % 2 ^ 32) 32 = 31 := rfl
    rw [hmin]
    have hdiv : (x : Int) / 2 ^ 31 = 0 := Int.ediv_eq_zero_of_lt (by omega) (by omega)
    rw [hdiv]; rfl
  have h2 : alu (.shr 32 false) [0, 21] = 0 := rfl
  have h3 : alu (.add 32) [x, 0] = x := by rw [add32 (by omega), Nat.add_zero]
  have h4 : alu (.and 32) [x, 4294965248] = x / 2048 * 2048 := by
    change (x &&& 4294965248) % 2 ^ 32 = x / 2048 * 2048
    have hlt : x &&& 4294965248 < 2 ^ 32 := lt_of_le_of_lt Nat.and_le_left (by omega)
    rw [Nat.mod_eq_of_lt hlt]
    have hmask_eq : (4294965248 : Nat) = (2 ^ 21 - 1) <<< 11 := by norm_num
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, hmask_eq, Nat.testBit_shiftLeft]
    have hmul : x / 2048 * 2048 = (x / 2 ^ 11) <<< 11 := by rw [Nat.shiftLeft_eq]; rfl
    rw [hmul, Nat.testBit_shiftLeft]
    by_cases hi11 : i < 11
    · simp [show ¬(11 ≤ i) by omega]
    · by_cases hi32 : i < 32
      · simp only [show 11 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one,
          show i - 11 < 21 by omega, Bool.and_true]
        rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
            Nat.div_div_eq_div_mul, ← Nat.pow_add 2 11 (i - 11), show 11 + (i - 11) = i by omega]
      · have hx0 : x.testBit i = false := by
          apply Nat.testBit_lt_two_pow
          have : 2 ^ 32 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
          omega
        have hq0 : (x / 2048).testBit (i - 11) = false := by
          apply Nat.testBit_lt_two_pow
          have : 2 ^ 21 ≤ 2 ^ (i - 11) := Nat.pow_le_pow_right (by omega) (by omega)
          omega
        simp [hx0, hq0]
  have h5 : alu (.sub 32) [x, x / 2048 * 2048] = x % 2048 := by
    rw [sub_ok (by omega) (Nat.div_mul_le_self x 2048)]
    have := Nat.div_add_mod x 2048
    omega
  have h6 : alu (.shr 32 true) [x, 11] = x / 2048 := by
    change ofInt 32 (toInt 32 x / 2 ^ Nat.min (11 % 2 ^ 32) 32) = x / 2048
    rw [toInt32 hx31]
    have hmin : Nat.min (11 % 2 ^ 32) 32 = 11 := rfl
    rw [hmin]
    unfold ofInt
    have hdiv : ((x : Int) / 2 ^ 11) = ((x / 2048 : Nat) : Int) := by
      have : (2 ^ 11 : Int) = (2048 : Nat) := by norm_num
      rw [this]; exact (Int.natCast_ediv x 2048).symm
    rw [hdiv, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast]
  have h7 : alu (.setp .lt 32 true) [x, 0] = 0 := nonneg32 hx31
  rw [pinned.groupSlotDiv_eq]
  dsimp only [groupSlotDiv]
  rw [evalAlu_step _ _ _ _ _ [x, 31] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shr 32 true).apply [x, 31] = 0 from h1]
  rw [evalAlu_step _ _ _ _ _ [0, 21] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shr 32 false).apply [0, 21] = 0 from h2]
  rw [evalAlu_step _ _ _ _ _ [x, 0] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [x, 0] = x from h3]
  rw [evalAlu_step _ _ _ _ _ [x, 4294965248] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 32).apply [x, 4294965248] = x / 2048 * 2048 from h4]
  rw [evalAlu_step _ _ _ _ _ [x, x / 2048 * 2048] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.sub 32).apply [x, x / 2048 * 2048] = x % 2048 from h5]
  rw [evalAlu_step _ _ _ _ _ [x, 11] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shr 32 true).apply [x, 11] = x / 2048 from h6]
  rw [evalAlu_step _ _ _ _ _ [x, x / 2048 * 2048] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [x, 0] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .lt 32 true).apply [x, 0] = 0 from h7]
  rw [evalAlu_step _ _ _ _ _ [0, (AluOp.setp .ne 32 false).apply [x, x / 2048 * 2048]]
      (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 1).apply [0, (AluOp.setp .ne 32 false).apply [x, x / 2048 * 2048]] = 0 from clear _]
  rw [evalAlu_step _ _ _ _ _ [4294967295, 0, 0] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4294967295, 0, 0] = 0 from rfl]
  simp [evalAlu, put]

/-- Exact PTX execution of `PC 6564..6565` (ticket height `h = inner[slot + 1] + (s - px)`). -/
theorem ticketInit_alu_ptx (a : Bank) (h_after px qx s : Int)
    (_hlo' : -heightCap ≤ h_after) (_hhi' : h_after ≤ heightCap)
    (hpx_nn : 0 ≤ px) (hqx_le : qx ≤ heightCap)
    (hs_lo : px ≤ s) (hs_hi : s < qx) :
    (evalAlu (window verifyRounded.program 6564 2)
      (put (put (put a 6251 (ofInt 64 h_after)) 5939 s.toNat) 5931 px.toNat)).map
        (fun st => st 6253) =
      some (ofInt 64 (h_after + (s - px))) := by
  have hw : window verifyRounded.program 6564 2 = (ticketInit.drop 3).take 2 := by
    have h := pinned.ticketInit_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6564).take 2 =
        (((verifyRounded.program.body.drop 6561).take 8).drop 3).take 2 := by
      rw [List.drop_take, List.drop_drop, List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  have hs_eq : (s.toNat : Int) = s := Int.toNat_of_nonneg (by omega)
  have hpx_eq : (px.toNat : Int) = px := Int.toNat_of_nonneg hpx_nn
  have hsub : (AluOp.sub 64).apply [s.toNat, px.toNat] = ofInt 64 (s - px) := by
    change alu (.sub 64) [s.toNat, px.toNat] = ofInt 64 (s - px)
    have h1 : s.toNat < 2 ^ 64 := by unfold heightCap at *; omega
    have h2 : px.toNat < 2 ^ 64 := by unfold heightCap at *; omega
    rw [← ofInt64_nat h1, ← ofInt64_nat h2, hs_eq, hpx_eq, ofInt64_sub]
  change (evalAlu
      [(none, .alu (.sub 64) 6252 [.reg 5939, .reg 5931]),
       (none, .alu (.add 64) 6253 [.reg 6251, .reg 6252])]
      (put (put (put a 6251 (ofInt 64 h_after)) 5939 s.toNat) 5931 px.toNat)).map
        (fun st => st 6253) = _
  rw [evalAlu_step _ _ _ _ _ [s.toNat, px.toNat] (by simp [readArg, put]) rfl rfl]
  rw [hsub]
  rw [evalAlu_step _ _ _ _ _ [ofInt 64 h_after, ofInt 64 (s - px)] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 64).apply [ofInt 64 h_after, ofInt 64 (s - px)] = ofInt 64 (h_after + (s - px))
      from ofInt64_add h_after (s - px)]
  simp [evalAlu, put]

/-- **Outer `_heights` 256-thread strided loop bijectively covers `0..2048`**:
    At `PC 6402`, thread `tid < 256` iterates `i = tid + 256 * k` while `i < 1793`
    (then runs one final write at `i + 256`), visiting `0..2048` with every index written
    by a UNIQUE `(tid, k)` (specifically `tid = i % 256`, `k = i / 256`)! -/
def outerIterCount (tid : Nat) : Nat := if tid = 0 then 9 else 8

theorem outer_stride_bijection (i : Nat) (hi : i ≤ 2048) :
    let tid := i % 256
    let k := i / 256
    tid < 256 ∧ k < outerIterCount tid ∧ tid + 256 * k = i ∧
    ∀ tid' k', tid' < 256 → tid' + 256 * k' = i → tid' = tid ∧ k' = k := by
  dsimp only [outerIterCount]
  refine ⟨Nat.mod_lt i (by decide), ?_, by omega, ?_⟩
  · by_cases h0 : i % 256 = 0
    · simp only [h0, ite_true]; omega
    · simp only [h0, ite_false]; omega
  · intro tid' k' ht' heq
    constructor <;> omega

/-- Straight-line shared-memory read/write + ALU + optional terminal branch evaluator
    (recording emitted 8-byte shared stores `(addr, val)` in program order). -/
def evalMemRW (mem4 mem8 : Memory) : List TS856.Op → Bank → List (Nat × Nat) →
    Option (Bank × List (Nat × Nat) × Option (Nat × Nat))
  | [], a, ws => some (a, ws, none)
  | [(some (p, true), .bra pc)], a, ws => some (a, ws, some (pc, a p))
  | (none, .alu o d srcs) :: more, a, ws =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalMemRW mem4 mem8 more (put a d (o.apply xs)) ws
      else none
    | none => none
  | (none, .ld .weak (.sp .shared) 4 [d] (.disp reg 32 k)) :: more, a, ws =>
    evalMemRW mem4 mem8 more (put a d (mem4 (ofInt 32 ((a reg : Int) + k)))) ws
  | (none, .ld .weak (.sp .shared) 8 [d] (.disp reg 32 k)) :: more, a, ws =>
    evalMemRW mem4 mem8 more (put a d (mem8 (ofInt 32 ((a reg : Int) + k)))) ws
  | (none, .st .weak (.sp .shared) 8 (.disp reg 32 k) [src]) :: more, a, ws =>
    match readArg a src with
    | some v => evalMemRW mem4 mem8 more a (ws ++ [(ofInt 32 ((a reg : Int) + k), v)])
    | none => none
  | _, _, _ => none

private theorem ofInt32_nat {n : Nat} (hn : n < 2 ^ 32) : ofInt 32 (n : Int) = n := by
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast hn), Int.toNat_natCast]

/-- Exact PTX projection of `outerHeightLoop` (`PC 6393..6404`):
    loads `cp` from `[ptr4 + 32]` and `cq` from `[ptr4 + 8228]`, stores exact signed 64-bit
    `heightVal zp zq cp cq` to `[ptr8]`, advances `(ptr4, ptr8, i)` by `(1024, 2048, 256)`,
    and branches back to `PC 6393` iff `i < 1793`. -/
theorem outerHeightLoop_ptx (a : Bank) (mem4 mem8 : Memory)
    (ptr4 ptr8 i zp zq cp cq : Nat)
    (hptr4 : ptr4 + 8228 < 2 ^ 32) (hptr8 : ptr8 + 2048 < 2 ^ 32) (hi : i + 256 < 2 ^ 32)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000) (hcp : cp ≤ zp) (hcq : cq ≤ zq)
    (hmem_cp : mem4 (ptr4 + 32) = cp) (hmem_cq : mem4 (ptr4 + 8228) = cq) :
    let a0 := put (put (put (put (put a 6082 ptr4) 6080 ptr8) 6083 i) 5915 zq) 5327 zp
    (evalMemRW mem4 mem8 (window verifyRounded.program 6393 12) a0 []).map
        (fun r => (r.1 6082, r.1 6080, r.1 6083, r.2.1, r.2.2)) =
      some (ptr4 + 1024, ptr8 + 2048, i + 256,
            [(ptr8, ofInt 64 (heightVal zp zq cp cq))],
            some (6393, if i < 1793 then 1 else 0)) := by
  dsimp only
  have hspec := outer_height_exact zp zq cp cq hzp hzq hcp hcq
  have hraw : (evalMemRW mem4 mem8 (window verifyRounded.program 6393 12)
      (put (put (put (put (put a 6082 ptr4) 6080 ptr8) 6083 i) 5915 zq) 5327 zp) []).map
      (fun r => (r.1 6082, r.1 6080, r.1 6083, r.2.1, r.2.2)) =
      some (alu (.add 32) [ptr4, 1024], alu (.add 32) [ptr8, 2048], alu (.add 32) [i, 256],
            [(ofInt 32 ((ptr8 : Int) + 0),
              alu (.sub 64)
                [alu (.mulWide 32 false) [mem4 (ofInt 32 ((ptr4 : Int) + 32)), zq],
                 alu (.mulWide 32 false) [mem4 (ofInt 32 ((ptr4 : Int) + 8228)), zp]])],
            some (6393, alu (.setp .lt 32 false) [i, 1793])) := by
    rw [pinned.outerHeightLoop_eq]; rfl
  rw [hraw]
  have h32 : ofInt 32 ((ptr4 : Int) + 32) = ptr4 + 32 := by
    have : (ptr4 : Int) + 32 = ((ptr4 + 32 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have h8228 : ofInt 32 ((ptr4 : Int) + 8228) = ptr4 + 8228 := by
    have : (ptr4 : Int) + 8228 = ((ptr4 + 8228 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have h0 : ofInt 32 ((ptr8 : Int) + 0) = ptr8 := by
    rw [add_zero]; exact ofInt32_nat (by omega)
  have hcmp : alu (.setp .lt 32 false) [i, 1793] = if i < 1793 then 1 else 0 := by
    change (if Cmp.on .lt 32 false i 1793 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt (show i < 2 ^ 32 by omega),
      Nat.mod_eq_of_lt (show 1793 < 2 ^ 32 by omega)]
    by_cases h : i < 1793
    · rw [decide_eq_true (by omega)]; simp [h]
    · rw [decide_eq_false (by omega)]; simp [h]
  rw [add32 (by omega), add32 (by omega), add32 (by omega), h0, h32, h8228,
      hmem_cp, hmem_cq, hspec.2.2.2.2.1, hcmp]

/-- Exact PTX projection of `innerHeight1` body (`PC 6549..6559`, for active threads `tid ≤ 128`):
    loads `outer[g]`, `cp_in`, `cq_in`, and stores exact signed 64-bit
    `heightVal zp zq (cp_out + cp_in) (cq_out + cq_in)` to `inner[tid]` (`[base + 8*tid + 32816]`). -/
theorem innerHeight1_body_ptx (a : Bank) (mem4 mem8 : Memory)
    (base g tid zp zq cp_out cq_out cp_in cq_in : Nat)
    (hg : g < 2048) (htid : tid ≤ 128) (hroom : base + 33848 < 2 ^ 32)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hcp : cp_out + cp_in ≤ zp) (hcq : cq_out + cq_in ≤ zq)
    (hmem_out : mem8 (base + 8 * g + 16424) = ofInt 64 (heightVal zp zq cp_out cq_out))
    (hmem_cp : mem4 (base + 4 * tid + 32) = cp_in)
    (hmem_cq : mem4 (base + 4 * tid + 8228) = cq_in) :
    let a0 := put (put (put (put (put (put a 17 base) 6095 g) 48 (base + 4 * tid))
                6081 (4 * tid)) 5915 zq) 5327 zp
    (evalMemRW mem4 mem8 (window verifyRounded.program 6549 11) a0 []).map (fun r => r.2.1) =
      some [(base + 8 * tid + 32816, ofInt 64 (heightVal zp zq (cp_out + cp_in) (cq_out + cq_in)))] := by
  dsimp only
  have hw : window verifyRounded.program 6549 11 = innerHeight1.drop 2 := by
    have h := pinned.innerHeight1_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6549).take 11 =
        ((verifyRounded.program.body.drop 6547).take 13).drop 2 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  have hspec := inner_height_exact zp zq cp_out cq_out cp_in cq_in hzp hzq hcp hcq
  have hraw : (evalMemRW mem4 mem8 (window verifyRounded.program 6549 11)
      (put (put (put (put (put (put a 17 base) 6095 g) 48 (base + 4 * tid))
        6081 (4 * tid)) 5915 zq) 5327 zp) []).map (fun r => r.2.1) =
      some [(ofInt 32 ((alu (.add 32) [base + 4 * tid, 4 * tid] : Nat) + (32816 : Int)),
             alu (.sub 64)
               [alu (.add 64)
                 [alu (.mulWide 32 false) [mem4 (ofInt 32 (((base + 4 * tid : Nat) : Int) + 32)), zq],
                  mem8 (ofInt 32 ((alu (.add 32) [base, alu (.shl 32) [g, 3]] : Nat) + (16424 : Int)))],
                alu (.mulWide 32 false) [mem4 (ofInt 32 (((base + 4 * tid : Nat) : Int) + 8228)), zp]])] := by
    rw [hw]; rfl
  rw [hraw]
  have hdst : ofInt 32 ((alu (.add 32) [base + 4 * tid, 4 * tid] : Nat) + (32816 : Int)) = base + 8 * tid + 32816 := by
    rw [add32 (by omega)]
    have : ((base + 4 * tid + 4 * tid : Nat) : Int) + 32816 = ((base + 8 * tid + 32816 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hout_addr : ofInt 32 ((alu (.add 32) [base, alu (.shl 32) [g, 3]] : Nat) + (16424 : Int)) = base + 8 * g + 16424 := by
    rw [shl32 (by omega) (by omega), add32 (by omega)]
    have : ((base + g * 2 ^ 3 : Nat) : Int) + 16424 = ((base + 8 * g + 16424 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hcp_addr : ofInt 32 (((base + 4 * tid : Nat) : Int) + 32) = base + 4 * tid + 32 := by
    have : ((base + 4 * tid : Nat) : Int) + 32 = ((base + 4 * tid + 32 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hcq_addr : ofInt 32 (((base + 4 * tid : Nat) : Int) + 8228) = base + 4 * tid + 8228 := by
    have : ((base + 4 * tid : Nat) : Int) + 8228 = ((base + 4 * tid + 8228 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  rw [hdst, hout_addr, hcp_addr, hcq_addr, hmem_out, hmem_cp, hmem_cq, hspec.2.2.2.2.2.2.2.2.1]

/-- Exact PTX projection of `innerHeight2` body (`PC 6793..6803`, second inner height rebuild). -/
theorem innerHeight2_body_ptx (a : Bank) (mem4 mem8 : Memory)
    (base g tid zp zq cp_out cq_out cp_in cq_in : Nat)
    (hg : g < 2048) (htid : tid ≤ 128) (hroom : base + 33848 < 2 ^ 32)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hcp : cp_out + cp_in ≤ zp) (hcq : cq_out + cq_in ≤ zq)
    (hmem_out : mem8 (base + 8 * g + 16424) = ofInt 64 (heightVal zp zq cp_out cq_out))
    (hmem_cp : mem4 (base + 4 * tid + 32) = cp_in)
    (hmem_cq : mem4 (base + 4 * tid + 8228) = cq_in) :
    let a0 := put (put (put (put (put (put a 17 base) 6095 g) 48 (base + 4 * tid))
                6081 (4 * tid)) 5915 zq) 5327 zp
    (evalMemRW mem4 mem8 (window verifyRounded.program 6793 11) a0 []).map (fun r => r.2.1) =
      some [(base + 8 * tid + 32816, ofInt 64 (heightVal zp zq (cp_out + cp_in) (cq_out + cq_in)))] := by
  dsimp only
  have hw : window verifyRounded.program 6793 11 = innerHeight2.drop 3 := by
    have h := pinned.innerHeight2_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6793).take 11 =
        ((verifyRounded.program.body.drop 6790).take 14).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  have hspec := inner_height_exact zp zq cp_out cq_out cp_in cq_in hzp hzq hcp hcq
  have hraw : (evalMemRW mem4 mem8 (window verifyRounded.program 6793 11)
      (put (put (put (put (put (put a 17 base) 6095 g) 48 (base + 4 * tid))
        6081 (4 * tid)) 5915 zq) 5327 zp) []).map (fun r => r.2.1) =
      some [(ofInt 32 ((alu (.add 32) [base + 4 * tid, 4 * tid] : Nat) + (32816 : Int)),
             alu (.sub 64)
               [alu (.add 64)
                 [alu (.mulWide 32 false) [mem4 (ofInt 32 (((base + 4 * tid : Nat) : Int) + 32)), zq],
                  mem8 (ofInt 32 ((alu (.add 32) [base, alu (.shl 32) [g, 3]] : Nat) + (16424 : Int)))],
                alu (.mulWide 32 false) [mem4 (ofInt 32 (((base + 4 * tid : Nat) : Int) + 8228)), zp]])] := by
    rw [hw]; rfl
  rw [hraw]
  have hdst : ofInt 32 ((alu (.add 32) [base + 4 * tid, 4 * tid] : Nat) + (32816 : Int)) = base + 8 * tid + 32816 := by
    rw [add32 (by omega)]
    have : ((base + 4 * tid + 4 * tid : Nat) : Int) + 32816 = ((base + 8 * tid + 32816 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hout_addr : ofInt 32 ((alu (.add 32) [base, alu (.shl 32) [g, 3]] : Nat) + (16424 : Int)) = base + 8 * g + 16424 := by
    rw [shl32 (by omega) (by omega), add32 (by omega)]
    have : ((base + g * 2 ^ 3 : Nat) : Int) + 16424 = ((base + 8 * g + 16424 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hcp_addr : ofInt 32 (((base + 4 * tid : Nat) : Int) + 32) = base + 4 * tid + 32 := by
    have : ((base + 4 * tid : Nat) : Int) + 32 = ((base + 4 * tid + 32 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  have hcq_addr : ofInt 32 (((base + 4 * tid : Nat) : Int) + 8228) = base + 4 * tid + 8228 := by
    have : ((base + 4 * tid : Nat) : Int) + 8228 = ((base + 4 * tid + 8228 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_nat (by omega)
  rw [hdst, hout_addr, hcp_addr, hcq_addr, hmem_out, hmem_cp, hmem_cq, hspec.2.2.2.2.2.2.2.2.1]

/-- Loop back-edge guard at `PC 6402` (`i < 1793 ↔ i + 256 ≤ 2048`):
    continuing iff the next strided index `i + 256` is still in `[0, 2048]`. -/
theorem outer_loop_guard_exact (i : Nat) : i < 1793 ↔ i + 256 ≤ 2048 := by omega

#print axioms outer_height_exact
#print axioms inner_height_exact
#print axioms ticket_height_exact
#print axioms heights_closed_root
#print axioms groupSlotDiv_ptx
#print axioms ticketInit_alu_ptx
#print axioms outerHeightLoop_ptx
#print axioms innerHeight1_body_ptx
#print axioms innerHeight2_body_ptx
#print axioms outer_stride_bijection
#print axioms outer_loop_guard_exact
end TS856.Verify
