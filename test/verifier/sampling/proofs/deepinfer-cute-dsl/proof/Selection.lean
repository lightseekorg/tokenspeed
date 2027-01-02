import Binding
namespace TS856
open Lachesis Lachesis.Front FixedSelection TwoLevel

/- The projected loop reads a deterministic CDF word supplied by the caller.
   A failure of the recognizer or a timeout returns none. Certified equality
   is pointwise for all initial bank values and for every valid draw. -/
def runLoop (code : List Op) (pc lo hi dr : Nat) (a : Bank)
    (mem : Memory) (base r : Nat) : Nat → Nat → Nat → Option Nat
  | 0, _, _ => none
  | fuel+1,l,h => do
    let t ← getLoop code pc lo hi dr a mem base r l h
    if t.2.2 = 0 then some t.1 else
      runLoop code pc lo hi dr a mem base r fuel t.1 t.2.1

theorem reduceLoop {code : List Op} {pc lo hi dr : Nat} {a : Bank}
    {mem : Memory} {base r : Nat} (wide : Bool)
    (eq : ∀ l h, getLoop code pc lo hi dr a mem base r l h =
      some (round wide mem base r l h)) (fuel l h : Nat) :
    runLoop code pc lo hi dr a mem base r fuel l h =
      walk (round wide) mem base r fuel l h := by
  induction fuel generalizing l h with
  | zero => rfl
  | succ n ih => simp [runLoop, walk, eq, ih]

def choose (d : KDecoded) (a : Bank) (outer : Memory) (inner : Nat → Memory)
    (base r : Nat) : Option Nat := do
  let g ← runLoop (window d 5797 19) 5797 5469 5468 5470 a outer base r 11 0 2048
  let s ← getResult (window d 5816 4) outer (put (put (put a 13 base) 5467 r) 5469 g) 5490
  let j ← runLoop (window d 5890 19) 5890 5563 5562 5490 a (inner g) base s 7 0 128
  getResult (window d 5909 2) (inner g) (put (put a 5469 g) 5563 j) 11

structure Inputs (gs : Groups) (outer : Memory) (inner : Nat → Memory)
    (base r : Nat) : Prop where
  groups : gs.length = 2048
  slots : ∀ (i : Nat) (g : List Nat), gs[i]? = some g → g.length = 128
  padding : ∀ (i : Nat) (g : List Nat) (j w : Nat), gs[i]? = some g → g[j]? = some w → 80 ≤ j → w = 0
  fits : (gs.map List.sum).sum < 2^32
  draw : r < (gs.map List.sum).sum
  before : Reads base outer (gs.map List.sum)
  after : ∀ (i : Nat) (g : List Nat), gs[i]? = some g → Reads base (inner i) g

theorem refine {d : KDecoded} (decoded : Matches d) (a : Bank) {gs : Groups}
    {outer : Memory} {inner : Nat → Memory} {base r : Nat}
    (h : Inputs gs outer inner base r) :
    choose d a outer inner base r = token 2048 (draw gs r) ∧
      ∃ id < 163840, choose d a outer inner base r = some id := by
  obtain ⟨i,s,z,hp,he,hs⟩ := exists_pick h.draw
  have cut := pick_cut he hp
  rw [List.getElem?_map] at he
  obtain ⟨g,hg,hz⟩ := Option.map_eq_some_iff.mp he
  have hz' : g.sum = z := hz
  have gl := h.slots i g hg
  have glen : (gs.map List.sum).length = 2048 := by simp [h.groups]
  have hi : i < 2048 := by rw [← glen]; exact cut.1.valid
  have gz : g.sum < 2^32 := by
    have bound := congrArg List.sum (List.take_append_drop (i+1) (gs.map List.sum))
    rw [List.sum_append,List.take_add_one,List.getElem?_map,hg] at bound
    simp only [Option.map_some, Option.toList_some, List.sum_append, List.sum_singleton] at bound
    have := h.fits
    omega
  obtain ⟨j,t,w,hq,hw,ht⟩ := exists_pick (ws:=g) (r:=s) (by omega)
  have ic := (pick_cut hw hq).1
  have hj : j < 128 := by rw [←gl];exact ic.valid
  have realSlot : j < 80 := by
    by_cases e : 80 ≤ j
    · have := h.padding i g j w hg hw e
      omega
    · omega
  have co : runLoop (window d 5797 19) 5797 5469 5468 5470 a outer base r 11 0 2048 = some i := by
    rw [decoded.outer, reduceLoop false (outer_projection a outer base r)]
    exact walk_ok false h.before glen.le h.fits cut.1 10 0 2048
      (by omega) hi glen.ge (by decide)
  have rem : getResult (window d 5816 4) outer
      (put (put (put a 13 base) 5467 r) 5469 i) 5490 = some s := by
    have hb := h.fits
    have hr := h.draw
    rw [decoded.rest, rest_projection,addr h.before.1 hi.le,
      h.before.2 i (by omega), sub_ok (by omega) cut.1.left, cut.2]
  have fine : runLoop (window d 5890 19) 5890 5563 5562 5490 a (inner i) base s 7 0 128 = some j := by
    rw [decoded.inner, reduceLoop true (inner_projection a (inner i) base s)]
    exact walk_ok true (h.after i g hg) (by omega) gz ic 6 0 128
      (by omega) hj gl.ge (by decide)
  have answer : choose d a outer inner base r = some (i+2048*j) := by
    simp [choose, co, rem, fine, decoded.joinID, id_ok _ _ hi hj, join_projection]
  have spec : draw gs r = some (i,j) := by simp [draw,hp,hg,hq]
  exact ⟨by rw [answer,spec];rfl, i+2048*j, by omega, answer⟩

theorem actual (d : KDecoded) (hdecode : decodeKernelText raw = .ok d)
    (a : Bank) (gs : Groups) (outer : Memory) (inner : Nat → Memory) (base r : Nat)
    (h : Inputs gs outer inner base r) :
    choose d a outer inner base r = token 2048 (draw gs r) ∧
      ∃ id < 163840, choose d a outer inner base r = some id := by
  have hd : d = raw.program := Except.ok.inj (hdecode.symm.trans raw.decoded)
  exact refine (hd.symm ▸ matches_raw) a h

#print axioms actual
end TS856
