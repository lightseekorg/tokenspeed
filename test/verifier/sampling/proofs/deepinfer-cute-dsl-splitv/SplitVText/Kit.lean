import Tools.Decode.Command

/-!
# Split-V CuTe DSL Lachesis 4.37 Kit & Opcode Hygiene Vocabulary

Shared definitions, ABI predicates (`sm_103a`, `.reqntid 256`), opcode-hygiene
predicates (`atom.global = 0`, `grid_sync = 0`, `div.approx = 0`), straight-line
projection `project` / `result`, and 32/64-bit word lemmas for all Split-V
CuTe DSL kernels.
-/

namespace SplitV
open Lachesis Lachesis.Front

abbrev Op := Guard Reg × Instr Reg
abbrev Bank := Reg → Nat
abbrev Memory := Nat → Nat

def window (d : KDecoded) (start n : Nat) : List Op := (d.body.drop start).take n

theorem window_of_body {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line) (i len : Nat) (h : i + len ≤ N) :
    window d i len = (List.range len).map (fun j => line (i + j)) := by
  unfold window
  rw [body]
  apply List.ext_getElem
  · simp; omega
  · intro j _ _
    simp

/-- Frontend hygiene required by `KernelClaim`: zero unmarked float rounding
and zero guarded uniform-register writes. -/
def Hygienic (d : KDecoded) : Prop := d.warned.unfused = 0 ∧ d.warned.guardedUni = 0

/-- Split-V CuTe DSL launch ABI on NVIDIA B300: `sm_103a`, `.reqntid 256, 1, 1`
(8 warps), pure single-CTA (no cluster peers, no paired-CTA ops). -/
def SplitVABI (d : KDecoded) : Prop :=
  d.target = .a 103 ∧ d.dirs = [.reqntid (256, 1, 1)] ∧ d.peers = false ∧ d.paired = false

/-- Decoded PTX kernel certificate matching `KernelClaim` hygiene and `SplitVABI`. -/
structure Certified (text : String) (d : KDecoded) : Prop where
  decoded : decodeKernelText text = .ok d
  hygienic : Hygienic d
  abi : SplitVABI d

theorem no_claim {txt : String} {d : KDecoded}
    (hd : decodeKernelText txt = .ok d) (nonzero : d.warned.unfused ≠ 0)
    (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim txt C := by
  rintro ⟨z, hz, ⟨h, _⟩, _⟩
  have he : z = d := Except.ok.inj (hz.symm.trans hd)
  exact nonzero (congrArg (fun a : KDecoded => a.warned.unfused) he.symm |>.trans h)

theorem claim_hygiene {txt : String} {d : KDecoded} (c : Certified txt d) :
    ∃ z, decodeKernelText txt = .ok z ∧ z.warned.unfused = 0 ∧ z.warned.guardedUni = 0 :=
  ⟨d, c.decoded, c.hygienic⟩

/-! ### Opcode Hygiene Predicates -/

/-- True for any global, generic, cluster, async, or CAS-spin atomic/reduction.
Intra-CTA `.atom _ (.sp .shared)` is explicitly distinguished. -/
def isGlobalOrGenericAtom : Op → Bool
  | (_, .atom _ (.sp .shared) _ _ _ _ _) => false
  | (_, .atom ..) => true
  | (_, .red _ (.sp .shared) _ _ _ _ _) => false
  | (_, .red ..) => true
  | (_, .redAsync ..) => true
  | (_, .casSpin ..) => true
  | _ => false

/-- True for any atomic or reduction instruction (including shared memory). -/
def isAnyAtom : Op → Bool
  | (_, .atom ..) | (_, .red ..) | (_, .redAsync ..) | (_, .casSpin ..) => true
  | _ => false

/-- True for intra-CTA shared-memory atomic instructions. -/
def isSharedAtom : Op → Bool
  | (_, .atom _ (.sp .shared) _ _ _ _ _) => true
  | _ => false

/-- True for any grid/cluster synchronization, cooperative-launch, spin-wait,
mbarrier wait-loop, fence, multimem, or peer-address-map instruction. -/
def isGridOrClusterSync : Op → Bool
  | (_, .cluArrive ..) | (_, .cluWait) | (_, .launchDependents)
  | (_, .clcQuery ..) | (_, .spin ..) | (_, .casSpin ..)
  | (_, .arrive ..) | (_, .waitLoop ..) | (_, .fence ..)
  | (_, .multimem ..) | (_, .mapa ..) => true
  | _ => false

/-- True for any approximate/full division or reciprocal (`div.approx`, `div.full`, `rcp.approx`). -/
def isDivOrRcpApprox : Op → Bool
  | (_, .approx (.div _) _ _ _) | (_, .approx .rcp _ _ _) => true
  | _ => false

/-- True for any `approx` instruction (e.g. `ex2.approx`, `lg2.approx`, `div.approx`). -/
def isAnyApprox : Op → Bool
  | (_, .approx ..) => true
  | _ => false

/-- True iff branch target (if any) stays strictly within `[0, n)`. -/
def branchTargetInBounds (n : Nat) : Op → Bool
  | (_, .bra pc) => decide (pc < n)
  | (_, .brx _ pcs) => pcs.all (fun pc => decide (pc < n))
  | _ => true

/-- Combined mandatory global opcode-hygiene check (`atom.global = 0`,
`grid_sync = 0`, `div.approx/rcp.approx = 0`, `bra < N`). -/
def isCleanOp (N : Nat) (op : Op) : Bool :=
  !isGlobalOrGenericAtom op &&
  !isGridOrClusterSync op &&
  !isDivOrRcpApprox op &&
  branchTargetInBounds N op

/-- Stronger predicate for the 9 non-histogram kernels: zero atomics of ANY kind. -/
def isCleanNoAtomOp (N : Nat) (op : Op) : Bool :=
  !isAnyAtom op &&
  !isGridOrClusterSync op &&
  !isDivOrRcpApprox op &&
  branchTargetInBounds N op

/-- Strongest predicate for `draw_or_verify`: zero atomics AND zero `approx` ops. -/
def isCleanDrawOp (N : Nat) (op : Op) : Bool :=
  !isAnyAtom op &&
  !isGridOrClusterSync op &&
  !isAnyApprox op &&
  branchTargetInBounds N op

theorem all_of_body {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line) (p : Op → Bool) :
    d.body.all p = (List.range N).all (fun i => p (line i)) := by
  rw [body, List.all_map]
  rfl

def matchingPCs (p : Op → Bool) (body : List Op) : List Nat :=
  (body.zipIdx.filter (fun x => p x.1)).map Prod.snd

private theorem zipIdx_map_range_aux (f : Nat → Op) (n k : Nat) :
    ((List.range n).map (fun i => f (k + i))).zipIdx k =
      (List.range n).map (fun i => (f (k + i), k + i)) := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_cons, List.zipIdx_cons, Nat.add_zero]
    congr 1
    simp only [List.map_map, Function.comp_def]
    have hshift : (fun x => f (k + (x + 1))) = (fun x => f ((k + 1) + x)) := by
      funext x; congr 1; omega
    have hshift2 : (fun x => (f (k + (x + 1)), k + (x + 1))) =
        (fun x => (f ((k + 1) + x), (k + 1) + x)) := by
      funext x
      rw [show k + (x + 1) = (k + 1) + x by omega]
    rw [hshift, hshift2]
    exact ih (k + 1)

theorem matchingPCs_of_body {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line) (p : Op → Bool) :
    matchingPCs p d.body = (List.range N).filter (fun i => p (line i)) := by
  unfold matchingPCs
  rw [body]
  have hz := zipIdx_map_range_aux line N 0
  simp only [Nat.zero_add] at hz
  rw [hz, List.filter_map, List.map_map]
  suffices ∀ xs : List Nat,
      (List.filter (fun x => p x.1) (List.map (fun i => (line i, i)) xs)).map Prod.snd =
        xs.filter (fun i => p (line i)) by
    simpa [List.filter_map, List.map_map] using this (List.range N)
  intro xs
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.filter_cons]
    cases p (line x) <;> simp [ih]

theorem matchingPCs_eq_nil_of_all_false {p : Op → Bool} {body : List Op}
    (h : body.all (fun op => !p op) = true) :
    matchingPCs p body = [] := by
  unfold matchingPCs
  rw [List.map_eq_nil_iff, List.filter_eq_nil_iff]
  intro x hx
  have h1 := List.mem_zipIdx hx
  have hmem : x.1 ∈ body := by
    have hlt : x.2 < body.length := by omega
    have h2 : x.1 = body[x.2]'hlt := by simpa [hlt] using h1.2
    rw [h2]
    exact List.getElem_mem hlt
  have hall := List.all_eq_true.mp h x.1 hmem
  simpa using hall

theorem isCleanOp_of_noAtom {N : Nat} {op : Op}
    (h : isCleanNoAtomOp N op = true) : isCleanOp N op = true := by
  unfold isCleanNoAtomOp at h
  unfold isCleanOp
  cases op with
  | mk g ins =>
    cases ins <;> simp_all [isAnyAtom, isGlobalOrGenericAtom]

theorem isCleanNoAtomOp_of_draw {N : Nat} {op : Op}
    (h : isCleanDrawOp N op = true) : isCleanNoAtomOp N op = true := by
  unfold isCleanDrawOp at h
  unfold isCleanNoAtomOp
  cases op with
  | mk g ins =>
    cases ins <;> simp_all [isAnyApprox, isDivOrRcpApprox]

theorem clean_unpack (d : KDecoded)
    (h : d.body.all (isCleanOp d.body.length) = true) :
    matchingPCs isGlobalOrGenericAtom d.body = [] ∧
    matchingPCs isGridOrClusterSync d.body = [] ∧
    matchingPCs isDivOrRcpApprox d.body = [] ∧
    d.body.all (branchTargetInBounds d.body.length) = true := by
  have ha : ∀ op ∈ d.body, isCleanOp d.body.length op = true := List.all_eq_true.mp h
  refine ⟨matchingPCs_eq_nil_of_all_false ?_,
    matchingPCs_eq_nil_of_all_false ?_,
    matchingPCs_eq_nil_of_all_false ?_,
    List.all_eq_true.mpr ?_⟩
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanOp at h1; simp_all
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanOp at h1; simp_all
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanOp at h1; simp_all
  · intro op hop
    have h1 := ha op hop; unfold isCleanOp at h1; simp_all

theorem draw_clean_unpack (d : KDecoded)
    (h : d.body.all (isCleanDrawOp d.body.length) = true) :
    matchingPCs isAnyAtom d.body = [] ∧
    matchingPCs isGridOrClusterSync d.body = [] ∧
    matchingPCs isAnyApprox d.body = [] ∧
    d.body.all (branchTargetInBounds d.body.length) = true := by
  have ha : ∀ op ∈ d.body, isCleanDrawOp d.body.length op = true := List.all_eq_true.mp h
  refine ⟨matchingPCs_eq_nil_of_all_false ?_,
    matchingPCs_eq_nil_of_all_false ?_,
    matchingPCs_eq_nil_of_all_false ?_,
    List.all_eq_true.mpr ?_⟩
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanDrawOp at h1; simp_all
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanDrawOp at h1; simp_all
  · exact List.all_eq_true.mpr fun op hop => by
      have h1 := ha op hop; unfold isCleanDrawOp at h1; simp_all
  · intro op hop
    have h1 := ha op hop; unfold isCleanDrawOp at h1; simp_all

/-! ### Straight-Line Projection & 32/64-Bit Word Arithmetic Lemmas -/

def put (a : Bank) (i v : Nat) : Bank := fun j => if j = i then v else a j

def readArg (a : Bank) : Src Reg → Option Nat
  | .reg i => some (a i)
  | .imm n => some n
  | _ => none

abbrev Outcome := Bank × Option (Nat × Nat)

def unpackInto (a : Bank) (w x : Nat) : List (Reg × Nat) → Bank
  | [] => a
  | (d, i) :: more => unpackInto (put a d (bits x (i * w) w)) w x more

def project (mem : Memory) : List Op → Bank → Option Outcome
  | [], a => some (a, none)
  | [(some (p, true), .bra pc)], a => some (a, some (pc, a p))
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | none => none
    | some xs =>
      if xs.length = o.arity then
        match o.unspec xs with
        | some _ => none
        | none => project mem more (put a d (o.apply xs))
      else none
  | (none, .unpack w ds (.reg r)) :: more, a =>
    project mem more (unpackInto a w (a r) ds.zipIdx)
  | (none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) :: more, a =>
    project mem more (put a d (mem (ofInt 64 ((a r : Int) + off)) % 2 ^ (8 * k)))
  | (none, .ld .weak (.sp .param) k [d] (.imm addr)) :: more, a =>
    project mem more (put a d (mem addr % 2 ^ (8 * k)))
  | _, _ => none

def result (code : List Op) (mem : Memory) (a : Bank) (dst : Reg) : Option Nat :=
  match project mem code a with
  | some (b, none) => some (b dst)
  | _ => none

def alu := AluOp.apply

theorem deterministic (o : AluOp) (xs : List Nat) (h : o.unspec xs = none) (v : Nat) :
    o.gives xs v = true ↔ v = o.apply xs := by
  simp [AluOp.gives, h]

theorem put_self (a : Bank) (i v : Nat) : put a i v i = v := by simp [put]

theorem put_ne (a : Bank) {i j : Nat} (v : Nat) (h : j ≠ i) : put a i v j = a j := by
  simp [put, h]

theorem project_nil (mem : Memory) (a : Bank) : project mem [] a = some (a, none) := rfl

theorem project_bra (mem : Memory) (p pc : Nat) (a : Bank) :
    project mem [(some (p, true), .bra pc)] a = some (a, some (pc, a p)) := rfl

theorem project_alu {mem : Memory} {o : AluOp} {d : Reg} {srcs : List (Src Reg)}
    {more : List Op} {a : Bank} {xs : List Nat}
    (hxs : srcs.mapM (readArg a) = some xs)
    (har : xs.length = o.arity) (hu : o.unspec xs = none) :
    project mem ((none, .alu o d srcs) :: more) a =
      project mem more (put a d (o.apply xs)) := by
  simp only [project, hxs, har, ite_true, hu]

theorem project_unpack {mem : Memory} {w : Nat} {ds : List Reg} {r : Reg}
    {more : List Op} {a : Bank} :
    project mem ((none, .unpack w ds (.reg r)) :: more) a =
      project mem more (unpackInto a w (a r) ds.zipIdx) := rfl

theorem project_ld_global {mem : Memory} {k : Nat} {d r : Reg} {off : Int}
    {more : List Op} {a : Bank} :
    project mem ((none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) :: more) a =
      project mem more (put a d (mem (ofInt 64 ((a r : Int) + off)) % 2 ^ (8 * k))) := rfl

theorem project_ld_param {mem : Memory} {k : Nat} {d : Reg} {addr : Nat}
    {more : List Op} {a : Bank} :
    project mem ((none, .ld .weak (.sp .param) k [d] (.imm addr)) :: more) a =
      project mem more (put a d (mem addr % 2 ^ (8 * k))) := rfl

theorem result_of_project {code : List Op} {mem : Memory} {a b : Bank} {dst : Reg}
    (h : project mem code a = some (b, none)) :
    result code mem a dst = some (b dst) := by
  unfold result
  rw [h]

theorem toInt64_of_lt {x : Nat} (h : x < 2 ^ 63) : Lachesis.toInt 64 x = (x : Int) := by
  unfold Lachesis.toInt
  rw [Nat.mod_eq_of_lt (by omega)]
  exact ite_eq_left h

theorem ofInt64_of_lt {x : Nat} (h : x < 2 ^ 64) : Lachesis.ofInt 64 (x : Int) = x := by
  unfold Lachesis.ofInt
  rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast h), Int.toNat_natCast]

theorem toInt64_ofInt64 {z : Int} (hlo : -(2 ^ 63) ≤ z) (hhi : z < 2 ^ 63) :
    Lachesis.toInt 64 (Lachesis.ofInt 64 z) = z := by
  unfold Lachesis.toInt Lachesis.ofInt
  have h0 : (0 : Int) ≤ z % (2 ^ 64 : Int) := Int.emod_nonneg z (by decide)
  have hlt : z % (2 ^ 64 : Int) < (2 ^ 64 : Int) := Int.emod_lt_of_pos z (by decide)
  have hnat : (z % (2 ^ 64 : Int)).toNat < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hnat]
  by_cases hz : 0 ≤ z
  · have hm : z % (2 ^ 64 : Int) = z := Int.emod_eq_of_lt hz (by omega)
    rw [hm, ite_eq_left (by omega)]
    omega
  · have hm : z % (2 ^ 64 : Int) = z + 2 ^ 64 := by
      have : (z + 2 ^ 64) % (2 ^ 64 : Int) = z + 2 ^ 64 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      rw [← this, Int.add_emod_right]
    rw [hm, ite_eq_right (by omega)]
    omega

theorem add_lt {w x y : Nat} (h : x + y < 2 ^ w) : alu (.add w) [x, y] = x + y :=
  Nat.mod_eq_of_lt h

theorem mulLo_lt {w x y : Nat} (h : x * y < 2 ^ w) : alu (.mulLo w) [x, y] = x * y :=
  Nat.mod_eq_of_lt h

theorem sub_le {w x y : Nat} (b : x < 2 ^ w) (o : y ≤ x) : alu (.sub w) [x, y] = x - y := by
  change ofInt w ((x : Int) - y) = _
  unfold ofInt
  have b' : (x : Int) < 2 ^ w := by exact_mod_cast b
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

theorem cvt_wide {x : Nat} (h : x < 2 ^ 32) : alu (.cvt 64 32 false) [x] = x := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt h, Nat.mod_eq_of_lt (by omega)]

theorem rem32 {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.rem 32 false) [x, y] = x % y := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem rem64 {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    alu (.rem 64 false) [x, y] = x % y := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem selp_eq (x y z : Nat) : alu .selp [x, y, z] = if z = 0 then y else x := rfl

end SplitV
