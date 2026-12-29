// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "checks.h"
#include "clang-tidy/ClangTidyCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Basic/OperatorKinds.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/SmallVector.h"

namespace clang::tidy::tokenspeed {
namespace {

enum class ContainerKind { kNone, kVector, kString };

ContainerKind classifyLinearReserveContainer(QualType type, bool unwrap_pointer) {
    if (type.isNull()) return ContainerKind::kNone;
    type = type.getNonReferenceType();
    if (unwrap_pointer && type->isPointerType()) {
        type = type->getPointeeType();
    }
    if (type.isNull() || type->isDependentType()) return ContainerKind::kNone;
    type = type.getCanonicalType().getUnqualifiedType();
    const auto* spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(type->getAsCXXRecordDecl());
    if (spec == nullptr || !spec->isInStdNamespace()) return ContainerKind::kNone;
    const llvm::StringRef name = spec->getName();
    if (name == "vector") return ContainerKind::kVector;
    if (name == "basic_string") return ContainerKind::kString;
    return ContainerKind::kNone;
}

bool isInStdRangesNamespace(const DeclContext* context) {
    bool in_std = false;
    bool in_ranges = false;
    for (; context != nullptr; context = context->getParent()) {
        if (const auto* ns = dyn_cast<NamespaceDecl>(context)) {
            if (ns->isStdNamespace()) in_std = true;
            if (ns->getIdentifier() != nullptr && ns->getName() == "ranges") in_ranges = true;
        }
    }
    return in_std && in_ranges;
}

bool hasVolatileRead(const Stmt* stmt) {
    if (stmt == nullptr) return false;
    if (const auto* cast = dyn_cast<CastExpr>(stmt)) {
        if (cast->getCastKind() == CK_LValueToRValue && cast->getSubExpr()->getType().isVolatileQualified()) {
            return true;
        }
    }
    for (const Stmt* child : stmt->children()) {
        if (hasVolatileRead(child)) return true;
    }
    return false;
}

bool isPointerArg(const Expr* object) {
    return object != nullptr && !object->getType().isNull() && object->getType()->isPointerType();
}

struct NormalizedObject {
    const Expr* expr;
    bool is_pointer;
};

NormalizedObject normalizeContainerObject(const Expr* expr, bool is_pointer) {
    while (expr != nullptr) {
        expr = expr->IgnoreParenImpCasts();
        if (const auto* cast = dyn_cast<ExplicitCastExpr>(expr)) {
            if (cast->getCastKind() == CK_NoOp) {
                expr = cast->getSubExpr();
                continue;
            }
        }
        if (!is_pointer) {
            if (const auto* unary = dyn_cast<UnaryOperator>(expr); unary != nullptr && unary->getOpcode() == UO_Deref) {
                expr = unary->getSubExpr();
                is_pointer = true;
                continue;
            }
            if (const auto* op = dyn_cast<CXXOperatorCallExpr>(expr);
                op != nullptr && op->getOperator() == OO_Star && op->getNumArgs() == 1) {
                expr = op->getArg(0);
                is_pointer = true;
                continue;
            }
        } else {
            if (const auto* unary = dyn_cast<UnaryOperator>(expr);
                unary != nullptr && unary->getOpcode() == UO_AddrOf) {
                expr = unary->getSubExpr();
                is_pointer = false;
                continue;
            }
            if (const auto* op = dyn_cast<CXXOperatorCallExpr>(expr);
                op != nullptr && op->getOperator() == OO_Arrow && op->getNumArgs() == 1) {
                expr = op->getArg(0);
                is_pointer = true;
                continue;
            }
        }
        break;
    }
    return NormalizedObject{expr, is_pointer};
}

bool sameNormalized(NormalizedObject a, NormalizedObject b, const ASTContext& context);

bool sameExpr(const Expr* a, const Expr* b, const ASTContext& context) {
    if (a == nullptr || b == nullptr) return false;
    a = a->IgnoreParenImpCasts();
    b = b->IgnoreParenImpCasts();
    if (isa<CXXThisExpr>(a) && isa<CXXThisExpr>(b)) {
        return true;
    }
    if (const auto* da = dyn_cast<DeclRefExpr>(a)) {
        const auto* db = dyn_cast<DeclRefExpr>(b);
        return db != nullptr && da->getDecl()->getCanonicalDecl() == db->getDecl()->getCanonicalDecl();
    }
    if (const auto* ma = dyn_cast<MemberExpr>(a)) {
        const auto* mb = dyn_cast<MemberExpr>(b);
        if (mb == nullptr || ma->getMemberDecl()->getCanonicalDecl() != mb->getMemberDecl()->getCanonicalDecl()) {
            return false;
        }
        return sameNormalized(normalizeContainerObject(ma->getBase(), isPointerArg(ma->getBase())),
                              normalizeContainerObject(mb->getBase(), isPointerArg(mb->getBase())), context);
    }
    if (const auto* sa = dyn_cast<ArraySubscriptExpr>(a)) {
        const auto* sb = dyn_cast<ArraySubscriptExpr>(b);
        return sb != nullptr && sameExpr(sa->getBase(), sb->getBase(), context) &&
               sameExpr(sa->getIdx(), sb->getIdx(), context);
    }
    if (const auto* oa = dyn_cast<CXXOperatorCallExpr>(a)) {
        const auto* ob = dyn_cast<CXXOperatorCallExpr>(b);
        if (ob == nullptr || oa->getOperator() != ob->getOperator() || oa->getNumArgs() != ob->getNumArgs()) {
            return false;
        }
        for (unsigned i = 0; i < oa->getNumArgs(); ++i) {
            if (!sameExpr(oa->getArg(i), ob->getArg(i), context)) return false;
        }
        return true;
    }
    if (const auto* ca = dyn_cast<CXXMemberCallExpr>(a)) {
        const auto* cb = dyn_cast<CXXMemberCallExpr>(b);
        if (cb == nullptr || ca->getNumArgs() != cb->getNumArgs()) return false;
        const CXXMethodDecl* ma = ca->getMethodDecl();
        const CXXMethodDecl* mb = cb->getMethodDecl();
        if (ma == nullptr || mb == nullptr || ma->getIdentifier() == nullptr || mb->getIdentifier() == nullptr ||
            ma->getName() != mb->getName()) {
            return false;
        }
        if (!sameNormalized(normalizeContainerObject(ca->getImplicitObjectArgument(),
                                                     isPointerArg(ca->getImplicitObjectArgument())),
                            normalizeContainerObject(cb->getImplicitObjectArgument(),
                                                     isPointerArg(cb->getImplicitObjectArgument())),
                            context)) {
            return false;
        }
        for (unsigned i = 0; i < ca->getNumArgs(); ++i) {
            if (!sameExpr(ca->getArg(i), cb->getArg(i), context)) return false;
        }
        return true;
    }
    llvm::FoldingSetNodeID lhs;
    llvm::FoldingSetNodeID rhs;
    a->Profile(lhs, context, /*Canonical=*/true);
    b->Profile(rhs, context, /*Canonical=*/true);
    return lhs == rhs;
}

bool sameNormalized(NormalizedObject a, NormalizedObject b, const ASTContext& context) {
    return a.is_pointer == b.is_pointer && sameExpr(a.expr, b.expr, context);
}

bool isSelfSizeOrCapacityCall(const Expr* expr, NormalizedObject target, ContainerKind kind,
                              const ASTContext& context) {
    if (expr == nullptr) return false;
    expr = expr->IgnoreParenImpCasts();
    if (const auto* member_call = dyn_cast<CXXMemberCallExpr>(expr)) {
        if (member_call->getNumArgs() != 0) return false;
        const CXXMethodDecl* method = member_call->getMethodDecl();
        if (method == nullptr || method->getIdentifier() == nullptr) return false;
        const llvm::StringRef name = method->getName();
        const bool is_metric =
            name == "size" || name == "capacity" || (kind == ContainerKind::kString && name == "length");
        if (!is_metric) return false;
        const Expr* obj = member_call->getImplicitObjectArgument();
        if (obj == nullptr || obj->isTypeDependent()) return false;
        return sameNormalized(normalizeContainerObject(obj, isPointerArg(obj)), target, context);
    }
    if (const auto* op_call = dyn_cast<CXXOperatorCallExpr>(expr)) {
        if (op_call->getOperator() != OO_Call || op_call->getNumArgs() != 2) return false;
        const auto* callee_ref = dyn_cast<DeclRefExpr>(op_call->getArg(0)->IgnoreParenImpCasts());
        if (callee_ref == nullptr) return false;
        const NamedDecl* decl = callee_ref->getDecl();
        if (decl == nullptr || decl->getIdentifier() == nullptr) return false;
        const llvm::StringRef name = decl->getName();
        if (name != "size" && name != "ssize") return false;
        if (!isInStdRangesNamespace(decl->getDeclContext())) return false;
        const Expr* arg = op_call->getArg(1);
        return sameNormalized(normalizeContainerObject(arg, /*is_pointer=*/false), target, context);
    }
    if (const auto* call = dyn_cast<CallExpr>(expr)) {
        if (call->getNumArgs() != 1) return false;
        const FunctionDecl* callee = call->getDirectCallee();
        if (callee == nullptr || callee->getIdentifier() == nullptr) return false;
        const llvm::StringRef name = callee->getName();
        if (name != "size" && name != "ssize") return false;
        if (!callee->isInStdNamespace() && !isInStdRangesNamespace(callee->getDeclContext())) return false;
        const Expr* arg = call->getArg(0);
        return sameNormalized(normalizeContainerObject(arg, /*is_pointer=*/false), target, context);
    }
    return false;
}

// Unwraps casts, single-element brace initializers, and local integer aliases.
// Local tracing is intentionally flow-insensitive: `const` locals are unwrapped
// both when decomposing additive terms and when checking for self-scaling,
// while non-const locals are unwrapped only when checking for self-scaling to
// avoid false positives on valid geometric growth stored in a local variable.
const Expr* unwrapIntegerExpr(const Expr* expr, bool allow_non_const_locals,
                              llvm::SmallVectorImpl<const VarDecl*>& visited) {
    while (expr != nullptr) {
        expr = expr->IgnoreParenImpCasts();
        if (const auto* init = dyn_cast<InitListExpr>(expr)) {
            if (init->getNumInits() != 1) break;
            expr = init->getInit(0);
            continue;
        }
        if (const auto* cast = dyn_cast<ExplicitCastExpr>(expr)) {
            const Expr* inner = cast->getSubExpr()->IgnoreParenImpCasts();
            if (const auto* init = dyn_cast<InitListExpr>(inner)) {
                if (init->getNumInits() != 1) break;
                inner = init->getInit(0)->IgnoreParenImpCasts();
            }
            if (!cast->getType()->isIntegerType() || !inner->getType()->isIntegerType()) break;
            expr = inner;
            continue;
        }
        if (const auto* ref = dyn_cast<DeclRefExpr>(expr)) {
            const auto* var = dyn_cast_or_null<VarDecl>(ref->getDecl());
            if (var != nullptr && var->isLocalVarDecl() && !isa<ParmVarDecl>(var) &&
                !var->getType()->isReferenceType() && var->getType()->isIntegerType() &&
                (allow_non_const_locals || var->getType().isConstQualified()) &&
                !var->getType().isVolatileQualified() && var->hasInit() && visited.size() < 8 &&
                std::find(visited.begin(), visited.end(), var) == visited.end()) {
                visited.push_back(var);
                expr = var->getInit();
                continue;
            }
        }
        break;
    }
    return expr;
}

bool containsSelfSizeOrCapacity(const Expr* expr, NormalizedObject target, ContainerKind kind,
                                const ASTContext& context, llvm::SmallVectorImpl<const VarDecl*>& visited) {
    if (expr == nullptr) return false;
    const std::size_t saved = visited.size();
    expr = unwrapIntegerExpr(expr, /*allow_non_const_locals=*/true, visited);
    bool found = false;
    if (isSelfSizeOrCapacityCall(expr, target, kind, context)) {
        found = true;
    } else if (expr != nullptr) {
        for (const Stmt* child : expr->children()) {
            if (const auto* child_expr = dyn_cast_or_null<Expr>(child)) {
                if (containsSelfSizeOrCapacity(child_expr, target, kind, context, visited)) {
                    found = true;
                    break;
                }
            }
        }
    }
    visited.truncate(saved);
    return found;
}

struct AdditiveSummary {
    unsigned positive_self_terms{0};
    bool has_non_const_positive_delta{false};
    bool has_other_self_scaling{false};
    std::int64_t const_delta_sum{0};
};

bool tryRecordConstantDelta(const Expr* expr, int sign, const ASTContext& context, AdditiveSummary& summary) {
    if (expr == nullptr) return false;
    expr = expr->IgnoreParenImpCasts();
    if (expr->isTypeDependent() || expr->isValueDependent()) return false;
    const std::optional<llvm::APSInt> value = expr->getIntegerConstantExpr(context);
    if (!value.has_value()) return false;
    if (value->isZero()) return true;

    std::optional<std::int64_t> delta;
    if (value->isSigned() && value->isSignedIntN(62)) {
        const std::int64_t raw = value->getSExtValue();
        delta = sign > 0 ? raw : -raw;
    } else if (!value->isSigned() && value->isIntN(62)) {
        const auto mag = static_cast<std::int64_t>(value->getZExtValue());
        delta = sign > 0 ? mag : -mag;
    }

    if (delta.has_value()) {
        const std::int64_t d = *delta;
        const bool overflows_pos = d > 0 && summary.const_delta_sum > std::numeric_limits<std::int64_t>::max() - d;
        const bool overflows_neg = d < 0 && summary.const_delta_sum < std::numeric_limits<std::int64_t>::min() - d;
        if (!overflows_pos && !overflows_neg) {
            summary.const_delta_sum += d;
            return true;
        }
        if (overflows_pos) summary.has_non_const_positive_delta = true;
        return true;
    }

    if ((sign > 0 && !value->isNegative()) || (sign < 0 && value->isNegative())) {
        summary.has_non_const_positive_delta = true;
    }
    return true;
}

void collectAdditiveTerms(const Expr* expr, int sign, NormalizedObject target, ContainerKind kind,
                          const ASTContext& context, llvm::SmallVectorImpl<const VarDecl*>& visited,
                          AdditiveSummary& summary) {
    if (expr == nullptr) return;
    if (tryRecordConstantDelta(expr, sign, context, summary)) return;
    const std::size_t saved = visited.size();
    expr = unwrapIntegerExpr(expr, /*allow_non_const_locals=*/false, visited);
    if (expr == nullptr) {
        visited.truncate(saved);
        return;
    }
    if (tryRecordConstantDelta(expr, sign, context, summary)) {
        visited.truncate(saved);
        return;
    }
    if (const auto* bin = dyn_cast<BinaryOperator>(expr)) {
        if (bin->getOpcode() == BO_Add) {
            collectAdditiveTerms(bin->getLHS(), sign, target, kind, context, visited, summary);
            collectAdditiveTerms(bin->getRHS(), sign, target, kind, context, visited, summary);
            visited.truncate(saved);
            return;
        }
        if (bin->getOpcode() == BO_Sub) {
            collectAdditiveTerms(bin->getLHS(), sign, target, kind, context, visited, summary);
            collectAdditiveTerms(bin->getRHS(), -sign, target, kind, context, visited, summary);
            visited.truncate(saved);
            return;
        }
    }
    if (const auto* unary = dyn_cast<UnaryOperator>(expr)) {
        if (unary->getOpcode() == UO_Plus) {
            collectAdditiveTerms(unary->getSubExpr(), sign, target, kind, context, visited, summary);
            visited.truncate(saved);
            return;
        }
        if (unary->getOpcode() == UO_Minus) {
            collectAdditiveTerms(unary->getSubExpr(), -sign, target, kind, context, visited, summary);
            visited.truncate(saved);
            return;
        }
    }
    if (isSelfSizeOrCapacityCall(expr, target, kind, context)) {
        if (sign > 0) {
            ++summary.positive_self_terms;
        } else {
            summary.has_other_self_scaling = true;
        }
        visited.truncate(saved);
        return;
    }
    if (containsSelfSizeOrCapacity(expr, target, kind, context, visited)) {
        summary.has_other_self_scaling = true;
        visited.truncate(saved);
        return;
    }
    if (sign > 0) {
        summary.has_non_const_positive_delta = true;
    }
    visited.truncate(saved);
}

class IncrementalReserveCheck final : public ClangTidyCheck {
public:
    using ClangTidyCheck::ClangTidyCheck;

    void registerMatchers(ast_matchers::MatchFinder* finder) override {
        using namespace ast_matchers;
        finder->addMatcher(cxxMemberCallExpr(callee(cxxMethodDecl(hasName("reserve"))), argumentCountIs(1),
                                             isExpansionInFileMatching("(^|/)tokenspeed-scheduler/(csrc|bindings)/"))
                               .bind("call"),
                           this);
    }

    void check(const ast_matchers::MatchFinder::MatchResult& result) override {
        const auto* call = result.Nodes.getNodeAs<CXXMemberCallExpr>("call");
        if (call == nullptr) return;
        const Expr* receiver = call->getImplicitObjectArgument();
        const Expr* arg = call->getArg(0);
        if (receiver == nullptr || arg == nullptr || receiver->isTypeDependent() || arg->isTypeDependent() ||
            arg->isValueDependent()) {
            return;
        }
        const ContainerKind kind = classifyLinearReserveContainer(receiver->getType(), /*unwrap_pointer=*/true);
        if (kind == ContainerKind::kNone) return;

        const auto& context = *result.Context;
        if (receiver->HasSideEffects(context, /*IncludePossibleEffects=*/false) || hasVolatileRead(receiver)) {
            return;
        }

        const NormalizedObject target = normalizeContainerObject(receiver, isPointerArg(receiver));
        if (target.expr == nullptr) return;

        llvm::SmallVector<const VarDecl*, 8> visited;
        AdditiveSummary summary;
        collectAdditiveTerms(arg, /*sign=*/1, target, kind, context, visited, summary);
        const bool has_positive_delta = summary.has_non_const_positive_delta || summary.const_delta_sum > 0;
        if (summary.positive_self_terms == 1 && !summary.has_other_self_scaling && has_positive_delta) {
            diag(call->getExprLoc(),
                 "incremental reserve(size() + n) defeats geometric growth and causes O(n^2) reallocations; "
                 "omit reserve for incremental appends or grow capacity geometrically");
        }
    }
};

}  // namespace

void registerIncrementalReserveCheck(ClangTidyCheckFactories& factories) {
    factories.registerCheck<IncrementalReserveCheck>("tokenspeed-incremental-reserve");
}

}  // namespace clang::tidy::tokenspeed
