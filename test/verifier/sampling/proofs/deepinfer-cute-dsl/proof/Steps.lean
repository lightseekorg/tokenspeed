import Project
namespace TS856
open Lachesis Lachesis.Front

set_option maxHeartbeats 3000000

-- A bank completes *undefined* registers arbitrarily. A successful
-- Lachesis step cannot read any of them.
def Extends (a : Bank) (s : TState Reg) :=
  ∀ j v, s.regs j = some v → a j = v

theorem extends_put {a : Bank} {s : TState Reg} (e : Extends a s) (d v : Nat) :
    Extends (put a d v) ((s.set d v).adv) := by
  intro i y hy
  by_cases eq : i = d
  · simp [TState.adv,TState.set,eq] at hy
    simp [put,eq,hy]
  · simp [TState.adv,TState.set,eq] at hy
    simpa [put,eq] using e i y hy

variable {L : Type} {env : Env Reg L} {s t : TState Reg} {obs : StepOut L}
    {told : Told} {pick : Pick}

theorem args_equal {a : Bank} (e : Extends a s) (xs : List (Src Reg)) (vs us : List Nat)
    (v : xs.mapM (s.val env) = some vs) (u : xs.mapM (readArg a) = some us) :
    vs = us := by
  induction xs generalizing vs us with
  | nil => simp at v u; exact v.trans u.symm
  | cons x xs ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff,
      Option.pure_def, Option.some.injEq] at v u
    obtain ⟨m,hm,w,hw,rfl⟩ := v
    obtain ⟨n,hn,z,hz,rfl⟩ := u
    have he : m = n := by
      cases x with
      | reg j => exact ((e j m hm).symm.trans (Option.some.inj hn))
      | imm j => exact Option.some.inj (hm.symm.trans hn)
      | shared => contradiction
      | disp => contradiction
    rw [he, ih _ _ hw hz]

-- Each constructor requires a real successful model step. Reads also
-- carry a premise tying the value delivered to the CDF memory oracle.
inductive Span {L : Type} (env : Env Reg L) (mem : Memory) :
    List Op → TState Reg → TState Reg → Prop
  | done (s : TState Reg) : Span env mem [] s s
  | op {o : AluOp} {d : Reg} {xs : List (Src Reg)} {code : List Op} {s t u : TState Reg} {told : Told} {pick : Pick} {obs : StepOut L}
     (line : step env s told pick none (.alu o d xs) = some (obs,u))
     (more : Span env mem code u t) :
     Span env mem ((none,.alu o d xs)::code) s t
  | read {d reg : Reg} {k : Int} {code : List Op} {s t u : TState Reg} {told : Told} {pick : Pick} {obs : StepOut L}
     (line : step env s told pick none (.ld .weak (.sp .shared) 4 [d] (.disp reg 32 k)) = some (obs,u))
     (cdf : ∀ v, s.regs reg = some v → (told.own 0).loaded 4 (pick.num 0) =
        mem (ofInt 32 ((v : Int)+k)))
     (more : Span env mem code u t) :
     Span env mem ((none,.ld .weak (.sp .shared) 4 [d] (.disp reg 32 k))::code) s t
  | jump {p : Reg} {pc : Nat} {s t : TState Reg} {told : Told} {pick : Pick} {obs : StepOut L}
     (line : step env s told pick (some (p,true)) (.bra pc) = some (obs,t)) :
     Span env mem [(some (p,true),.bra pc)] s t

def Exit (s t : TState Reg) (n : Nat) : Option (Nat × Nat) → Prop
  | none => t.pc = s.pc+n
  | some (dst,flag) => t.pc = if flag = 0 then s.pc+n else dst

theorem sound {mem : Memory} {code : List Op} (steps : Span env mem code s t)
    {a b : Bank} {exit : Option (Nat × Nat)}
    (e : Extends a s) (ok : project mem code a = some (b,exit)) :
    Extends b t ∧ Exit s t code.length exit := by
  induction steps generalizing a b exit with
  | done =>
    simp [project] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨e,rfl⟩
  | @op o d xs code s t u told pick obs line more ih =>
    change Instr.step env s told pick (.alu o d xs) = _ at line
    rw [Instr.step] at line
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq, Prod.mk.injEq, guard, ite_eq_left_iff] at line
    rw [project] at ok
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, guard] at ok
    obtain ⟨vs,hv,_,hg,_,rfl⟩ := line
    obtain ⟨us,hu,_,_,rest⟩ := ok
    obtain rfl := args_equal e xs _ _ hv hu
    cases free : o.unspec vs with
    | some z => simp [free] at rest
    | none =>
      have good : o.gives vs (pick.num 0) = true := by
        by_contra bad
        have no := hg (by intro z; exact bad z.2)
        contradiction
      have val := (deterministic o vs free _).mp good
      simp only [free] at rest
      rw [← val] at rest
      obtain ⟨h,ex⟩ := ih (extends_put e d (pick.num 0)) rest
      refine ⟨h,?_⟩
      cases exit <;> simpa [Exit,TState.adv,TState.set,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using ex
  | @read d reg k code s t u told pick obs line cdf more ih =>
    change Instr.step env s told pick (.ld .weak (.sp .shared) 4 [d] (.disp reg 32 k)) = _ at line
    rw [Instr.step] at line
    cases hv : s.regs reg with
    | none => simp [loadStep,TState.val,hv] at line
    | some v =>
      simp [loadStep, TState.val, hv, Option.bind_eq_some_iff] at line
      obtain ⟨_,_,_,rfl⟩ := line
      rw [project, e reg v hv, ← cdf v hv] at ok
      obtain ⟨h,ex⟩ := ih (extends_put e d ((told.own 0).loaded 4 (pick.num 0))) ok
      refine ⟨h,?_⟩
      cases exit <;> simpa [Exit,TState.adv,TState.set,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using ex
  | @jump p pc s t told pick obs line =>
    simp [project] at ok
    obtain ⟨rfl,rfl⟩ := ok
    cases hv : s.regs p with
    | none => simp [step,Guard.eval,TState.val,hv] at line
    | some v =>
      have eq := e p v hv
      by_cases vz : v = 0
      · simp [step,Guard.eval,TState.val,hv,vz] at line
        obtain ⟨_,rfl⟩ := line
        exact ⟨e,by simp [Exit,TState.adv,eq,vz]⟩
      · simp [step,Guard.eval,TState.val,hv,vz,Instr.step] at line
        obtain ⟨_,rfl⟩ := line
        exact ⟨e,by simp [Exit,eq,vz]⟩

#print axioms sound
end TS856
