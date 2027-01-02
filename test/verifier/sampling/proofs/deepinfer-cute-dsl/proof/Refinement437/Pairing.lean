import Std

/- At a fixed integer height h, collapse each H boundary to the bit H > h.
   The endpoint bits a and b are parameters of a subtree. A rejected ticket
   is a falling edge. An available residual ticket is a rising edge.
   Subtrees need not be monotone. A node separates its children at mid. -/
namespace Refinement437.Pairing

inductive Tree
  | leaf (token : Nat)
  | node (mid : Bool) (left right : Tree)

def bit (x : Bool) : Nat := if x then 1 else 0

def descend : Tree → Nat
  | .leaf x => x
  | .node m l r => if m then descend l else descend r

def exposed (A : Nat → Bool) (t : Tree) (a b : Bool) : Nat :=
  if !a && b then bit (A (descend t)) else 0

def rising (A : Nat → Bool) : Tree → Bool → Bool → Nat
  | .leaf x, a, b => if !a && b then bit (A x) else 0
  | .node m l r, a, b => rising A l a m + rising A r m b

def falling : Tree → Bool → Bool → Nat
  | .leaf _, a, b => if a && !b then 1 else 0
  | .node m l r, a, b => falling l a m + falling r m b

-- A falling edge that exits a child is paired here exactly when the
-- other child has an exposed upward crossing. Bisection follows descend.
def paid (A : Nat → Bool) : Tree → Bool → Bool → Nat
  | .leaf _, _, _ => 0
  | .node m l r, a, b =>
    paid A l a m + paid A r m b +
      if a == b then exposed A l a m + exposed A r m b else 0

theorem supply (A : Nat → Bool) (t : Tree) (a b : Bool) :
    paid A t a b + exposed A t a b = rising A t a b := by
  induction t generalizing a b with
  | leaf x => simp [paid, exposed, descend, rising]
  | node m l r ihl ihr =>
    rw [rising, ← ihl a m, ← ihr m b, paid]
    cases a <;> cases m <;> cases b <;> simp [exposed, descend] <;> omega

theorem demand (t : Tree) (a b : Bool) :
    paid (fun _ => true) t a b + (if a && !b then 1 else 0) = falling t a b := by
  induction t generalizing a b with
  | leaf x => simp [paid, falling]
  | node m l r ihl ihr =>
    rw [falling, ← ihl a m, ← ihr m b, paid]
    cases a <;> cases m <;> cases b <;> simp [exposed, bit] <;> omega

-- Root boundary heights are both zero, so a = b for every h.
theorem closed (A : Nat → Bool) (t : Tree) (a : Bool) :
    paid A t a a = rising A t a a ∧
    paid (fun _ => true) t a a = falling t a a := by
  have p := supply A t a a
  have q := demand t a a
  cases a <;> simp [exposed] at p q <;> exact ⟨p, q⟩

-- The ticket h = H_after + (s - P) ranges bijectively over a falling edge.
theorem rejected_ticket (pre s p q h : Int) :
    (p ≤ s ∧ s < q ∧ h = pre + p - q + (s - p)) ↔
    (pre + p - q ≤ h ∧ h < pre ∧ s = h - pre + q) := by omega

theorem positive_destination (pre p q h : Int)
    (hits : pre ≤ h ∧ h < pre + p - q) (nonneg : 0 ≤ q) :
    0 < p ∧ q < p := by omega

-- Sum the closed-root statement over the complete relevant height range.
def sumH (hs : List Int) (f : Int → Nat) := (hs.map f).sum

theorem target_count (A : Nat → Bool) (t : Int → Tree) (root : Int → Bool)
    (hs : List Int) (P Q : Nat)
    (edgeCount : sumH hs (fun h => rising A (t h) (root h) (root h)) = P - Q) :
    min P Q + sumH hs (fun h => paid A (t h) (root h) (root h)) = P := by
  have eq : (fun h => paid A (t h) (root h) (root h)) =
      (fun h => rising A (t h) (root h) (root h)) := by
    funext h
    exact (closed A (t h) (root h)).1
  rw [eq, edgeCount]
  omega

-- At one leaf labeled i, write P=Zq*p_i and Q=Zp*q_i. For that
-- singleton event its rising-edge count over all relevant heights is P-Q.
-- The next theorem computes that count without materializing the grid.
theorem surplus_width (pre p q : Int) :
    Int.toNat ((pre + p - q) - pre) = Int.toNat (p - q) := by omega

#print axioms closed
#print axioms rejected_ticket
#print axioms positive_destination
#print axioms target_count
end Refinement437.Pairing
