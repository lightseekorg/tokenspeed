import Proofs.Kit.Round
import Proofs.Kit.LemLast
import ScanPublish

/- Access phases for the unmasked ordinary path. Rounds are relative to
   the first scan barrier. Scratch and CDF live in disjoint shared words.
   Earlier kernel phases may use these addresses. -/
namespace TS856.Scan
open Lachesis Lachesis.Exec TwoLevel
set_option maxHeartbeats 5000000

def WritesAt (idx phase : Nat) : Prop :=
  phase = 0 ∨ (idx < 8 ∧ (phase=1 ∨ phase=4)) ∨
  (8 ≤ idx ∧ idx ≤ 2056 ∧ phase=2) ∨ (9 ≤ idx ∧ idx ≤ 136 ∧ phase=5)

def ReadsAt (idx write read : Nat) : Prop :=
  (idx < 8 ∧ ((write=1 ∧ read=2) ∨ (write=4 ∧ read=5))) ∨
  (8 ≤ idx ∧ idx ≤ 2056 ∧ write=2 ∧ read=3) ∨
  (idx=8 ∧ write=2 ∧ read=6) ∨
  (9 ≤ idx ∧ idx ≤ 136 ∧ write=5 ∧ read=6)

theorem order {idx store load other : Nat} (access : ReadsAt idx store load)
    (writer : WritesAt idx other) (different : other ≠ store) :
    other < store ∨ load < other := by
  unfold ReadsAt at access
  unfold WritesAt at writer
  omega

theorem precedes {idx store load : Nat} (access : ReadsAt idx store load) :
    store < load := by unfold ReadsAt at access;omega

variable {I : Ids} {E : Type} {X : Exec I E} [Fintype I.Th]
    {W : I.Cta → I.Loc} [∀ c, I.Lone (W c)]
    {Q N : I.Cta → Nat} {wt : I.Th → Nat} {ι ρ : E → Nat}

structure Ordinary (X : Exec I E) (W : I.Cta → I.Loc) (cta : I.Cta)
    (addr : Option Nat) (x : E) : Prop where
  own : ∃ t rec k u, X.ev x = .own t rec k u ∧ X.cta t = cta
  memory : X.IsMemOp x
  off : X.OffWords W x
  proxy : X.proxy x = .generic
  address : X.address x = addr

variable {c : I.Cta} {a : Option Nat} {writer reader : E}

theorem causality (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    (w : Ordinary X W c a writer) (r : Ordinary X W c a reader)
    (early : ρ writer < ρ reader) : X.Cause writer reader := by
  obtain ⟨_,_,_,_,x,xc⟩ := w.own
  obtain ⟨_,_,_,_,y,yc⟩ := r.own
  exact Rounds.cause ok rounds x y w.memory r.memory w.off r.off (xc.trans yc.symm)
    early w.proxy r.proxy (w.address.trans r.address.symm)

-- The read value is a conclusion. The inputs establish the access trace,
-- the order of barrier rounds, the write event and its footprint.
structure Epoch (X : Exec I E) (W : I.Cta → I.Loc) (ρ : E → Nat)
    (c : I.Cta) (a : Option Nat) (idx origin : Nat) (x r : E) : Prop where
  w : Ordinary X W c a x
  rd : Ordinary X W c a r
  read : X.Reads r
  noninit : ¬X.IsInit r
  written : X.Writes x
  same : X.fp x = X.fp r
  made : ¬X.IsInit x
  bytes : (X.fp r).length = 4
  byteWidth : ∀ l ∈ X.fp r, (X.space l).bits = 8
  phases : ∃ u v, ρ x = origin+u ∧ ρ r = origin+v ∧ ReadsAt idx u v
  -- Other writers to these bytes belong to the same CTA. A write from
  -- prior use is earlier than the scan. Within the scan, stages are
  -- constrained by the store sites, with at most one writer per word.
  writers : ∀ y, X.Writes y → X.Overlap y r → ¬X.IsInit y → y ≠ x → y ≠ r →
    Ordinary X W c a y ∧ (ρ y ≤ origin ∨
      ∃ p, ρ y = origin+p ∧ WritesAt idx p ∧ ρ y ≠ ρ x)

theorem visible (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    {idx origin value : Nat} (h : Epoch X W ρ c a idx origin writer reader)
    (store : X.wv writer = .num value) (fits : value < 2^32) :
    X.rv reader = .num value := by
  obtain ⟨u,v,hu,hv,access⟩ := h.phases
  have e := precedes access
  have lt : ρ writer < ρ reader := by omega
  have different : writer ≠ reader := by
    intro he;rw [he] at lt;omega
  rw [LemLast.rv_last ok h.read h.noninit h.written h.same h.made different
    (causality ok rounds h.w h.rd lt) _ _]
  · exact store
  · intro y hy ho ni ne nr
    obtain ⟨prior,stage⟩ := h.writers y hy ho ni ne nr
    have separated : ρ y < ρ writer ∨ ρ reader < ρ y := by
      rcases stage with init|⟨p,eq,mem,other⟩
      · unfold ReadsAt at access;omega
      · have := order access mem (by omega)
        omega
    rcases separated with first|last
    · exact Or.inl (causality ok rounds prior h.w first)
    · exact Or.inr (causality ok rounds h.rd prior last)
  · exact Or.inr ⟨value,8,store,h.byteWidth,by rw [h.bytes];exact fits⟩

#print axioms visible
end TS856.Scan
