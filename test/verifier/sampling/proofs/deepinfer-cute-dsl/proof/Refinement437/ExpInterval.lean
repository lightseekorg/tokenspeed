import Std

/- Bounds for exp(-n/d) without any native transcendental operation.
   The induction proof for this exact implementation is in Sampling/ExpBounds. -/
namespace Refinement437.ExpInterval

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

def initial (s n d : Nat) : Nat × Nat :=
  ((d - n) * s / d, ceilDiv (s * d) (d + n))

def square (s : Nat) (ab : Nat × Nat) : Nat × Nat :=
  (ab.1 ^ 2 / s, ceilDiv (ab.2 ^ 2) s)

def refine (s n d : Nat) : Nat → Nat × Nat
  | 0 => initial s n d
  | i + 1 => square s (refine s n d i)

def enclose (s n d steps : Nat) :=
  refine s n (d * 2 ^ steps) steps

def unit : Nat := 2 ^ 149
def scale : Nat := 2 ^ 320
def bounds (n : Nat) := enclose scale n unit 96

end Refinement437.ExpInterval
