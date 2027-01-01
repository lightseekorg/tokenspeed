import Observe
import ExpInterval

/-! Executable contracts for measurements. A certificate is about a supplied
    input/output pair; it makes no assertion about who produced that pair. -/
namespace Contract
open Model Observation

def D : Nat := 2^40
def ppm : Nat := 1000000

structure Step where
  p : Runs
  q : Runs
  draft : Nat
  coin : Nat
  deriving Lean.ToJson, Lean.FromJson, Repr, Inhabited

structure Question where
  kind : String
  weights : Runs
  param : Nat
  coins : List Nat
  chain : List Step
  deriving Lean.ToJson, Lean.FromJson, Repr, Inhabited

structure Record where
  problem : Question
  ids : List Int
  mass : List Nat
  grid : Nat
  tv_ppm : Nat
  deriving Lean.ToJson, Lean.FromJson, Repr, Inhabited

structure Grade where
  status : String
  expected : List Nat
  gap : Nat
  tv_ppm : Nat
  deriving Lean.ToJson, BEq, Repr, Inhabited

def width (xs : Runs) : Nat := (xs.map Prod.fst).sum
def positive (xs : Runs) : Nat := (xs.map fun (n,w) => if w > 0 then n else 0).sum
def weight (xs : Runs) (i : Nat) : Nat := prefixAt xs (i+1) - prefixAt xs i

def normalized (xs : Runs) : Bool :=
  xs.all (fun (n,w) => n > 0 && rn (w * weightStep) == w * weightStep) &&
  prefixAt xs (width xs) == D

def coinOK (k : Nat) : Bool := 0 < k && k < M

def valid (r : Record) : Bool := Id.run do
  let q := r.problem
  let x := q.weights
  let n := width x
  let live := positive x
  let filter := ["topk","topp","topp_all","minp","minp_fp32","logit_topk","logit_topp","logit_topp_all"].contains q.kind
  if n == 0 || live == 0 || r.tv_ppm > ppm || !q.coins.all coinOK then return false
  if !filter && !r.mass.isEmpty then return false
  if !(["reject","target"].contains q.kind) && !q.chain.isEmpty then return false
  if q.kind == "gumbel" || q.kind == "counts" then
    if !x.all (fun (m,w) => m > 0 && w ≤ 8) then return false
    return if q.kind == "gumbel" then q.coins.length == live && q.param == 0
           else q.coins.isEmpty && q.param > 0
  if ["logit_cdf","logit_topk","logit_topp","logit_topp_all"].contains q.kind then
    -- Zero denotes a mask, otherwise the score is -(w-1)/2^149.
    if !x.all (fun (m,w) => m > 0 && w ≤ 64*ExpInterval.unit+1 &&
        (w == 0 || rn (w-1) == w-1)) || !x.any (·.2 == 1) then return false
    if !filter then return q.coins.length == 1 && q.param == 0
    return q.coins.isEmpty && q.param > 0 &&
      q.param ≤ (if q.kind == "logit_topk" then n else M)
  if !normalized x then return false
  if filter then
    if !q.coins.isEmpty then return false
    return if q.kind == "topk" then 0 < q.param && q.param ≤ n
      else q.param ≤ M && (q.kind == "minp" || q.kind == "minp_fp32" || q.param > 0)
  if q.coins.length != 1 || q.param != 0 then return false
  if q.kind == "cdf" then return true
  return ["reject","target"].contains q.kind && !q.chain.isEmpty && q.chain.all (fun s =>
    normalized s.p && normalized s.q && width s.p == n && width s.q == n &&
    s.draft < n && weight s.q s.draft > 0 && coinOK s.coin &&
    (q.kind != "target" || weight s.q s.draft == D))

/-- A run with zero weight contributes no materialized elements. -/
def entries (xs : Runs) : List (Nat × Nat) := Id.run do
  let mut idx := 0
  let mut acc := #[]
  for (n,w) in xs do
    if w != 0 then
      for i in [:n] do acc := acc.push (idx+i,w)
    idx := idx+n
  return acc.toList

def ceil (x d : Nat) := (x+d-1)/d
def delta (x y : Nat) := max (x-y) (y-x)
def invalid (ref : List Nat) : Grade := ⟨"INVALID",ref,0,0⟩

def within (r : Record) (ref : List Nat) (exact : Bool) (e tv : Nat) : Grade :=
  let key := if e > r.grid || tv > r.tv_ppm then "OVER"
    else if exact && tv == 0 then "EXACT" else "WITHIN"
  ⟨key,ref,e,tv⟩

def idOk (v : Nat) (i : Int) : Bool := 0 ≤ i && i.toNat < v

def locateCoin (xs : Runs) (k : Nat) : Nat :=
  locate xs (k * prefixAt xs (width xs) / M)

/-- Distance to the two endpoints in 24-bit coin steps, even for an
    unnormalized residual law. A zero-weight item is never admissible. -/
def point (r : Record) (xs : Runs) (k : Nat) (i : Int) (ref : List Nat) (branch : Nat) : Grade :=
  let total := prefixAt xs (width xs)
  if !idOk (width xs) i then invalid ref
  else
    let cut := fun j => ceil (M * prefixAt xs j) total
    let gap := max (cut i.toNat-k) (k+1-cut (i.toNat+1))
    if weight xs i.toNat == 0 then ⟨"NO_SUPPORT",ref,max gap branch,0⟩
    else within r ref (gap == 0 && branch == 0) (max gap branch) 0

/-- Merge runs in linear time. The only use is the positive residual at
    the first rejected proposal. -/
def residual (p q : Runs) : Runs := Id.run do
  let mut xs := p
  let mut ys := q
  let mut zs := #[]
  for _ in [:p.length+q.length] do
    let (a,u)::as' := xs | break
    let (b,v)::bs' := ys | break
    let n := min a b
    zs := zs.push (n,u-v)
    xs := if a == n then as' else (a-n,u)::as'
    ys := if b == n then bs' else (b-n,v)::bs'
  return zs.toList

def acceptCut (q : Question) (s : Step) : Nat :=
  let numerator := weight s.p s.draft * M
  if q.kind == "target" then min M (numerator/D + 1)
  else min M (ceil numerator (weight s.q s.draft))

def expectedChain (q : Question) : List Nat := Id.run do
  let mut accepted := #[]
  for s in q.chain do
    if s.coin ≥ acceptCut q s then
      return (accepted.push (locateCoin (residual s.p s.q) q.coins.head!)).toList
    accepted := accepted.push s.draft
  return (accepted.push (locateCoin q.weights q.coins.head!)).toList

def rejection (r : Record) : Grade := Id.run do
  let q := r.problem
  let ref := expectedChain q
  let count := r.ids.length-1
  if r.ids.isEmpty || count > q.chain.length || !r.ids.all (idOk (width q.weights)) then
    return invalid ref
  let mut err := 0
  let mut law := q.weights
  for s in q.chain, id in r.ids, i in [:q.chain.length] do
    let cut := acceptCut q s
    if i == count then
      if cut == M then return ⟨"BAD_BRANCH",ref,0,0⟩
      err := max err (cut-s.coin)
      law := residual s.p s.q
      break
    if id.toNat != s.draft then return ⟨"BAD_PREFIX",ref,0,0⟩
    if weight s.p s.draft == 0 then return ⟨"NO_SUPPORT",ref,0,0⟩
    if cut ≤ 1 then return ⟨"BAD_BRANCH",ref,0,0⟩
    err := max err (s.coin+1-cut)
  return point r law q.coins.head! r.ids.getLast! ref err

/-- Exact total variation rounded up in millionths. -/
def tv (a b : List Nat) : Nat :=
  let z := a.sum
  let w := b.sum
  ceil (ppm * ((a.zip b).map (fun (x,y) => delta (x*w) (y*z))).sum) (2*z*w)

-- Structural recursion keeps the certificate kernel-reducible. Only
-- positive entries of the sparse filter inputs participate in ranking.
def insertBy {α : Type} (le : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y::ys => if le x y then x::y::ys else y::insertBy le x ys

def ranking (xs : Runs) (logits : Bool) : List (Nat × Nat) :=
  (entries xs).foldr (insertBy (fun a b => if a.2 == b.2 then decide (a.1 ≤ b.1)
    else if logits then decide (a.2 < b.2) else decide (a.2 > b.2))) []

def bounds (logits : Bool) (runs : Runs) : Runs × Runs := Id.run do
  if !logits then return (runs,runs)
  let pairs := runs.map fun (n,w) =>
    let (lo,hi) := if w == 0 then (0,0) else ExpInterval.bounds (w-1)
    ((n,lo),(n,hi))
  return (pairs.map Prod.fst,pairs.map Prod.snd)

def undecided : Grade := ⟨"UNRESOLVED",[],0,0⟩

def logitsPoint (r : Record) : Grade := Id.run do
  let xs := r.problem.weights
  let k := r.problem.coins.head!
  let [v] := r.ids | return invalid []
  if !idOk (width xs) v then return invalid []
  let (lo,hi) := bounds true xs
  let a := prefixAt lo (width xs)
  let b := prefixAt hi (width xs)
  let low := fun j => ceil (M * prefixAt lo j) b
  let high := fun j => ceil (M * prefixAt hi j) a
  let i := v.toNat
  let j := locateCoin lo k
  let ref := if high j ≤ k && k < low (j+1) then [j] else []
  if weight xs i == 0 then return ⟨"NO_SUPPORT",ref,0,0⟩
  let small := max (low i - k) (k+1 - high (i+1))
  let large := max (high i - k) (k+1 - low (i+1))
  if small > r.grid then return ⟨"OVER",ref,small,0⟩
  if large > r.grid || ref.isEmpty then return undecided
  return within r ref (i == j) large 0

/-- TV = 1 - sum min(p,q). Using lower numerators and an upper
    denominator for p gives an upper bound and conversely. -/
def variation (target actual : List Nat) (den : Nat) : Nat :=
  let total := actual.sum
  let overlap := ((target.zip actual).map (fun (x,y) => min (x*total) (y*den))).sum
  ceil (ppm * (total*den-overlap)) (total*den)

def selection (r : Record) : Grade := Id.run do
  let q := r.problem
  let logits := ["logit_topk","logit_topp","logit_topp_all"].contains q.kind
  let topk := q.kind == "topk" || q.kind == "logit_topk"
  let ties := q.kind == "topp_all" || q.kind == "logit_topp_all"
  let topp := ties || q.kind == "topp" || q.kind == "logit_topp"
  let ranked := ranking q.weights logits
  let ys := r.ids.map Int.toNat
  if !r.ids.all (idOk (width q.weights)) || ys.isEmpty || !(ys.zip (ys.drop 1)).all (fun (i,j) => i < j) then
    return invalid []
  if ys.any (fun i => weight q.weights i == 0) then return ⟨"NO_SUPPORT",[],0,0⟩
  let keepCount := min q.param ranked.length
  if topk && ys.length != keepCount then return invalid []
  if !r.mass.isEmpty && (r.mass.length != ys.length || r.mass.contains 0) then return invalid []
  if logits && r.mass.isEmpty then return invalid []
  let (lo,hi) := bounds logits q.weights
  let a := prefixAt lo (width lo)
  let b := prefixAt hi (width hi)
  let atK := ranked[keepCount-1]!.1
  let threshold := q.param * ranked.head!.2
  let cutoff := if q.kind == "minp_fp32" then rn threshold else threshold
  let mut beforeL := 0
  let mut beforeH := 0
  let mut groupL := 0
  let mut groupH := 0
  let mut last := 0
  let mut worstL := 0
  let mut worstH := 0
  let mut left := #[]
  let mut right := #[]
  let mut actual := #[]
  let mut ref := []
  for (i,w) in ranked, j in [:ranked.length] do
    let l := weight lo i
    let h := weight hi i
    -- An inclusive threshold keeps every equal score if the strictly
    -- greater scores alone have not yet reached the requested mass.
    if !ties || w != last then
      groupL := beforeL
      groupH := beforeH
      last := w
    if topp && q.param < M && groupL*M < q.param*b && groupH*M ≥ q.param*a then
      return undecided
    let expected := if topk then decide (j < keepCount)
      else if topp then q.param == M || groupH*M < q.param*a
      else decide (w*M ≥ cutoff)
    if expected then ref := insertBy (fun x y => x ≤ y) i ref
    let selected := ys.contains i
    left := left.push (if expected then l else 0)
    right := right.push (if expected then h else 0)
    let observed := if r.mass.isEmpty then w else r.mass[ys.idxOf i]?.getD 0
    actual := actual.push (if selected then observed else 0)
    if expected != selected then
      let (ll,lh,rl,rh) := if topk then (l*M,h*M,weight lo atK*M,weight hi atK*M)
        else if topp then (groupL*M,groupH*M,q.param*a,q.param*b)
        else (w*M,w*M,cutoff,cutoff)
      worstL := max worstL (ceil (max (ll-rh) (rl-lh)) b)
      worstH := max worstH (ceil (max (lh-rl) (rh-ll)) a)
    beforeL := beforeL+l
    beforeH := beforeH+h
  let lowTV := variation right.toList actual.toList left.toList.sum
  let highTV := variation left.toList actual.toList right.toList.sum
  let norm := if r.mass.isEmpty then 0 else ceil (delta r.mass.sum (2^149)*ppm) (2^149)
  if norm > r.tv_ppm then return ⟨"BAD_MASS",ref,worstL,lowTV⟩
  if worstL > r.grid || lowTV > r.tv_ppm then return ⟨"OVER",ref,worstL,lowTV⟩
  if worstH > r.grid || highTV > r.tv_ppm then return undecided
  return within r ref (ys == ref && norm == 0) worstH highTV

/-- Gumbel with score log w - log(-log u). The larger score is the
    greater of u^(1/w), compared by cross powers without logarithms. -/
def winner (q : Question) (favor : Option Nat) (e : Nat) : Nat := Id.run do
  let mut idx := 0
  let mut best := 0
  let mut wgt := 1
  for (i,w) in entries q.weights, k in q.coins do
    let v := if favor == some i then min (M-1) (k+e) else max 1 (k-e)
    if best^w * M^wgt < v^wgt * M^w then
      idx := i
      best := v
      wgt := w
  return idx

def race (r : Record) : Grade := Id.run do
  let q := r.problem
  let exact := winner q none 0
  let [v] := r.ids | return invalid [exact]
  if !idOk (width q.weights) v then return invalid [exact]
  if weight q.weights v.toNat == 0 then return ⟨"NO_SUPPORT",[exact],0,0⟩
  if v.toNat == exact then return ⟨"EXACT",[exact],0,0⟩
  let mut lo := 0
  let mut hi := M
  for _ in [:24] do
    let mid := (lo+hi)/2
    if winner q (some v.toNat) mid == v.toNat then hi := mid else lo := mid
  if hi == M then return ⟨"UNREACHABLE",[exact],M,0⟩
  return within r [exact] false hi 0

def grade (r : Record) : Grade := Id.run do
  let q := r.problem
  match q.kind with
  | "cdf" =>
    let k := q.coins.head!
    let ref := [locateCoin q.weights k]
    let [v] := r.ids | return invalid ref
    return point r q.weights k v ref 0
  | "logit_cdf" => return logitsPoint r
  | "gumbel" => return race r
  | "counts" =>
    let weights := ((entries q.weights).map Prod.snd) ++ [0]
    let counts := r.ids.map Int.toNat
    if !r.ids.all (· ≥ 0) || counts.length != weights.length || counts.sum != q.param then
      return invalid []
    let status := if counts.getLast! > 0 then "NO_SUPPORT" else "MEASURED"
    return ⟨status,[],0,tv weights counts⟩
  | "reject" | "target" => return rejection r
  | _ => return selection r

def failed (g : Grade) : Bool :=
  !["WITHIN","EXACT","MEASURED","UNRESOLVED","DEVIATION"].contains g.status

def explains (r : Record) (g : Grade) : Bool :=
  valid r && failed g && grade r == g

/-- A measurement without acceptance criteria. The exact comparison
    computes the lower endpoint when the real-valued reference is enclosed.
    Only structural violations have a failure verdict in this mode. -/
structure Sample where
  problem : Question
  ids : List Int
  mass : List Nat
  deriving Lean.ToJson, Lean.FromJson

def Sample.exact (s : Sample) : Record := ⟨s.problem,s.ids,s.mass,0,0⟩

def measure (s : Sample) : Grade :=
  let g := grade s.exact
  if ["WITHIN","OVER","BAD_MASS"].contains g.status then {g with status := "DEVIATION"}
  else g

def measured (s : Sample) (g : Grade) : Bool := valid s.exact && measure s == g

end Contract

namespace Contract

/-- Emit only parsed values, never user-provided source code. -/
def proof (r : Record) (g : Grade) (explore : Bool := false) : String :=
  let q := r.problem
  let steps := q.chain.map fun s => s!"⟨{s.p}, {s.q}, {s.draft}, {s.coin}⟩"
  let args := String.intercalate ", " steps
  let record := if explore then
      s!"def record : Contract.Sample := ⟨question, {r.ids}, {r.mass}⟩\n"
    else s!"def record : Contract.Record := ⟨question, {r.ids}, {r.mass}, {r.grid}, {r.tv_ppm}⟩\n"
  let name := if failed g then "violation" else "observation"
  let check := if explore then
      if failed g then "(Contract.measured record result && Contract.failed result)"
      else "Contract.measured record result"
    else "Contract.explains record result"
  let norm := if explore && !r.mass.isEmpty then
      let error := ceil (delta r.mass.sum (2^149)*ppm) (2^149)
      s!"theorem normalization : Contract.ceil (Contract.delta record.mass.sum (2^149)*Contract.ppm) (2^149) = {error} := by decide +kernel\n"
    else ""
  "import Contract\nset_option maxRecDepth 100000\nset_option maxHeartbeats 24000000\n" ++
  s!"def question : Contract.Question := ⟨{reprStr q.kind}, {q.weights}, {q.param}, {q.coins}, [{args}]⟩\n" ++
  record ++
  s!"def result : Contract.Grade := ⟨{reprStr g.status}, {g.expected}, {g.gap}, {g.tv_ppm}⟩\n" ++
  s!"theorem {name} : {check} = true := by\n  decide +kernel\n#print axioms {name}\n" ++ norm

end Contract
