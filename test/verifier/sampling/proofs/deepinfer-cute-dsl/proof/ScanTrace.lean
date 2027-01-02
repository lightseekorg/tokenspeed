import ScanFlow
import ScanRoute
namespace TS856.Scan.Flow
open Lachesis Lachesis.Front TwoLevel
set_option maxRecDepth 90000
set_option maxHeartbeats 50000000

def seen (marks : List Nat) (pc : Nat) := marks.filter (· < pc)
def mark (k : Kind) (p : Nat) := if expected p = k then [p] else []
def checkStep (p q : Nat) : Prop :=
  seen syncs q = seen syncs p ++ mark .sync p ∧
  seen shuffles q = seen shuffles p ++ mark .shuffle p ∧
  (∀ s ∈ writes, p ≤ s ∨ s < q)
instance (p q : Nat) : Decidable (checkStep p q) := by unfold checkStep; infer_instance

-- All edges are allowed except the zero-mass exit. Back edges include
-- every possible rejection retry and every possible search iteration.
def targets (p : Nat) : List Nat :=
  match expected p with
  | .branch q => if p = 5654 then [p+1] else [p+1,q]
  | .stop | .invalid => []
  | _ => [p+1]

theorem verified : ∀ i : Fin 347, ∀ q ∈ targets (5569+i.val), checkStep (5569+i.val) q := by
  decide +kernel

theorem local_step {p q : Nat} (lo : 5569 ≤ p) (hi : p < 5916) (h : q ∈ targets p) :
    checkStep p q := by
  have r := verified ⟨p-5569, by omega⟩
  simp only [show 5569 + (p - 5569) = p by omega] at r
  exact r q h

inductive Path : Nat → Nat → List Nat → Prop
  | done (p) : Path p p []
  | next {p q r xs} (lo : 5569 ≤ p) (hi : p < 5916) (edge : q ∈ targets p)
      (rest : Path q r xs) : Path p r (p::xs)

theorem extend {p r : Nat} {xs : List Nat} (path : Path p r xs) :
    seen syncs r = seen syncs p ++ xs.flatMap (mark .sync) ∧
    seen shuffles r = seen shuffles p ++ xs.flatMap (mark .shuffle) := by
  induction path with
  | done => simp
  | next lo hi edge _ ih =>
    obtain ⟨x,y,_⟩ := local_step lo hi edge
    simp only [ih.1,ih.2,x,y,List.flatMap_cons,List.append_assoc, and_self]

theorem complete {xs : List Nat} (path : Path 5569 5916 xs) :
    xs.flatMap (mark .sync) = syncs ∧ xs.flatMap (mark .shuffle) = shuffles := by
  obtain ⟨x,y⟩ := extend path
  exact ⟨x.symm,y.symm⟩

theorem each_store_once {p r s : Nat} {xs : List Nat} (path : Path p r xs) (hs : s ∈ writes) :
    xs.count s ≤ 1 ∧ (s < p → xs.count s = 0) := by
  induction path with
  | done => simp
  | @next p q r xs lo hi edge rest ih =>
    have earlier := (local_step lo hi edge).2.2 s hs
    by_cases h : p=s
    · subst p
      have l : s < q := by
        have tab : ∀ i : Fin 347, 5569+i.val ∈ writes →
            ∀ n ∈ targets (5569+i.val), 5569+i.val < n := by decide +kernel
        have t := tab ⟨s-5569, by omega⟩
        simp only [show 5569 + (s-5569) = s by omega] at t
        exact t hs q edge
      simp [ih.2 l]
    · rw [List.count_cons_of_ne h]
      exact ⟨ih.1,fun k => ih.2 (by omega)⟩

-- The only branch that can skip synchronization is disabled by the
-- total mass computed by the decoded scan.
theorem no_exit (xs : List Nat) (a : Bank) (z : 0 < xs.sum)
    (fit : xs.sum < 2^32) (size : xs.length = 2048) :
    (project (fun _ => 0) (window raw.program 5652 3)
       (put a 5319 (totalWord xs))).map Prod.snd = some (some (5911,0)) := by
  rw [pinned.checkZ_eq,totalWord_ok xs fit size]
  change some (some (5911,if Cmp.on .eq 32 false xs.sum 0 then 1 else 0)) = _
  have ne : Cmp.on .eq 32 false xs.sum 0 = false := by
    simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt fit, Nat.zero_mod]
    exact beq_eq_false_iff_ne.mpr (by omega)
  rw [ne]
  rfl

#print axioms complete
#print axioms each_store_once
#print axioms no_exit
end TS856.Scan.Flow
