import Certificate
namespace TS856
open Lachesis Lachesis.Front TwoLevel
set_option maxHeartbeats 3500000
variable {L : Type} {env : Env Reg L} {s t : TState Reg}

-- On a successful sequence of actual Lachesis steps, the new comparison
-- predicate controls the modeled PC. Only the loaded CDF word is supplied.
theorem loop_effect (code : List Op) (pc lo hi dr : Nat) (a : Bank)
    (mem : Memory) (base r l h : Nat) (wide : Bool)
    (steps : Span env mem code s t)
    (inputs : Extends (put (put (put (put a 13 base) lo l) hi h) dr r) s)
    (projection : getLoop code pc lo hi dr a mem base r l h =
       some (round wide mem base r l h)) :
    let v := round wide mem base r l h
    (∀ x, t.regs lo = some x → x = v.1) ∧
    (∀ y, t.regs hi = some y → y = v.2.1) ∧
    t.pc = (if v.2.2 = 0 then s.pc + code.length else pc) := by
  simp only [getLoop] at projection
  generalize hh : project mem code (put (put (put (put a 13 base) lo l) hi h) dr r) = output at projection
  rcases output with _ | ⟨b, _ | ⟨d,flag⟩⟩
  · contradiction
  · contradiction
  by_cases e : pc = d
  · subst d
    have eq : (b lo,b hi,flag) = round wide mem base r l h := by simpa [guard] using projection
    obtain ⟨ext,exit⟩ := sound steps inputs hh
    dsimp only
    rw [← eq]
    exact ⟨fun x hx => (ext lo x hx).symm,fun y hy => (ext hi y hy).symm,exit⟩
  · simp [guard,e] at projection

theorem outer_effect (a : Bank) (mem : Memory) (base r l h : Nat)
    (steps : Span env mem (window raw.program 5797 19) s t)
    (inputs : Extends (put (put (put (put a 13 base) 5469 l) 5468 h) 5470 r) s) :
    let v := round false mem base r l h
    (∀ x, t.regs 5469 = some x → x = v.1) ∧
    (∀ y, t.regs 5468 = some y → y = v.2.1) ∧
    t.pc = (if v.2.2 = 0 then s.pc + 19 else 5797) := by
  rw [matches_raw.outer] at steps
  exact loop_effect _ _ _ _ _ a mem base r l h false steps inputs (outer_projection _ _ _ _ _ _)

theorem inner_effect (a : Bank) (mem : Memory) (base r l h : Nat)
    (steps : Span env mem (window raw.program 5890 19) s t)
    (inputs : Extends (put (put (put (put a 13 base) 5563 l) 5562 h) 5490 r) s) :
    let v := round true mem base r l h
    (∀ x, t.regs 5563 = some x → x = v.1) ∧
    (∀ y, t.regs 5562 = some y → y = v.2.1) ∧
    t.pc = (if v.2.2 = 0 then s.pc + 19 else 5890) := by
  rw [matches_raw.inner] at steps
  exact loop_effect _ _ _ _ _ a mem base r l h true steps inputs (inner_projection _ _ _ _ _ _)

-- A concrete inhabited family in the arithmetic model. This does not
-- assert that the 256 physical threads realize the two tables.
def prefixMemory (xs : List Nat) : Memory := fun a => pref xs ((a-32)/4)
theorem readable (xs : List Nat) : Reads 0 (prefixMemory xs) xs := by
  refine ⟨by decide, fun i _ => ?_⟩
  unfold prefixMemory
  rw [show (0+4*i+32-32)/4 = i by omega]

def sparseRow := 1048576 :: List.replicate 127 (0:Nat)
def demo := List.replicate 2048 sparseRow
theorem populated (r : Nat) (hr : r < 2^31) :
    Inputs demo (prefixMemory (demo.map List.sum)) (fun _ => prefixMemory sparseRow) 0 r := by
  have z : (demo.map List.sum).sum = 2^31 := by
    simp only [demo,sparseRow,List.map_replicate,List.sum_cons,List.sum_replicate_nat]
    rfl
  have same (i : Nat) (g : List Nat) (h : demo[i]? = some g) : g = sparseRow := by
    obtain ⟨hi,hi'⟩ := List.getElem?_eq_some_iff.mp h
    exact hi'.symm.trans (List.getElem_replicate hi)
  refine ⟨by simp only [demo,List.length_replicate], ?_, ?_, by omega, by omega, readable _, ?_⟩
  · intro i g hg
    rw [same i g hg]
    rfl
  · intro i g j w hg hw hj
    rw [same i g hg] at hw
    cases j with
    | zero => omega
    | succ k =>
      obtain ⟨hk,e⟩ := List.getElem?_eq_some_iff.mp hw
      exact e.symm.trans (List.getElem_replicate (a:=0) (n:=127) (i:=k) (by rw [List.length_replicate]; change k+1 < 128 at hk; omega))
  · intro i g hg
    rw [same i g hg]
    exact readable _

#print axioms outer_effect
#print axioms inner_effect
#print axioms populated
end TS856
