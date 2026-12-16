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

#include <optional>

#include "clang-tidy/ClangTidyCheck.h"
#include "clang-tidy/ClangTidyModuleRegistry.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Expr.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/FoldingSet.h"

namespace clang::tidy {
namespace {

bool preservesRange(QualType from, QualType to, const ASTContext& context) {
    if (!from->isIntegerType() || !to->isIntegerType()) return false;
    if (from->isSignedIntegerType() == to->isSignedIntegerType()) {
        return context.getIntWidth(to) >= context.getIntWidth(from);
    }
    return to->isSignedIntegerType() && context.getIntWidth(to) > context.getIntWidth(from);
}

const Expr* operand(const Expr* expr, const ASTContext& context) {
    expr = expr->IgnoreParenImpCasts();
    while (const auto* cast = dyn_cast<ExplicitCastExpr>(expr)) {
        const Expr* inner = cast->getSubExpr()->IgnoreParenImpCasts();
        if (const auto* init = dyn_cast<InitListExpr>(inner)) {
            if (!cast->getType()->isIntegerType() || init->getNumInits() != 1) break;
            inner = init->getInit(0)->IgnoreParenImpCasts();
        }
        if (!preservesRange(inner->getType(), cast->getType(), context)) break;
        expr = inner;
    }
    return expr;
}

// Match the divisor's expression tree, including the receiver of a member
// access. A product may widen one factor on only one side of the division.
bool sameDivisor(const Expr* a, const Expr* b, const ASTContext& context) {
    a = operand(a, context);
    b = operand(b, context);
    if (const auto* left = dyn_cast<BinaryOperator>(a)) {
        const auto* right = dyn_cast<BinaryOperator>(b);
        return right && left->getOpcode() == right->getOpcode() &&
               sameDivisor(left->getLHS(), right->getLHS(), context) &&
               sameDivisor(left->getRHS(), right->getRHS(), context);
    }
    llvm::FoldingSetNodeID lhs, rhs;
    a->Profile(lhs, context, /*Canonical=*/true);
    b->Profile(rhs, context, /*Canonical=*/true);
    return lhs == rhs;
}

bool hasVolatileRead(const Stmt* stmt) {
    if (!stmt) return false;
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

const Expr* beforeMinusOne(const Expr* expr, const ASTContext& context) {
    const auto* sub = dyn_cast<BinaryOperator>(operand(expr, context));
    if (!sub || sub->getOpcode() != BO_Sub) return nullptr;
    const Expr* rhs = sub->getRHS();
    if (rhs->isTypeDependent() || rhs->isValueDependent() || rhs->IgnoreParenImpCasts()->getType()->isBooleanType()) {
        return nullptr;
    }
    const std::optional<llvm::APSInt> value = rhs->getIntegerConstantExpr(context);
    return value && *value == 1 ? sub->getLHS() : nullptr;
}

class CeilDivCheck final : public ClangTidyCheck {
public:
    using ClangTidyCheck::ClangTidyCheck;

    void registerMatchers(ast_matchers::MatchFinder* finder) override {
        using namespace ast_matchers;
        finder->addMatcher(binaryOperator(hasOperatorName("/"), hasType(isInteger()),
                                          isExpansionInFileMatching("(^|/)tokenspeed-scheduler/csrc/"),
                                          unless(hasAncestor(functionDecl(hasName("::tokenspeed::CeilDiv")))))
                               .bind("division"),
                           this);
    }

    void check(const ast_matchers::MatchFinder::MatchResult& result) override {
        const auto* division = result.Nodes.getNodeAs<BinaryOperator>("division");
        const auto& context = *result.Context;
        const Expr* divisor = division->getRHS();
        const Expr* numerator = division->getLHS();
        const Expr* sum = beforeMinusOne(numerator, context);
        const auto* add = dyn_cast<BinaryOperator>(operand(sum ? sum : numerator, context));
        if (!add || add->getOpcode() != BO_Add) return;

        // Skip divisors with definite side effects (increments, assignments) or
        // volatile reads. Plain getters such as store_.PrefixGranularity() are
        // unannotated calls, so IncludePossibleEffects=true would miss them;
        // IncludePossibleEffects=false treats volatile reads as possible
        // effects (and returns false for macro-expanded expressions), so check
        // volatile lvalue-to-rvalue reads explicitly.
        if (divisor->HasSideEffects(context, /*IncludePossibleEffects=*/false) || hasVolatileRead(divisor)) return;

        // Match a rounding -1 outside the sum or attached to either addend.
        // When the outer -1 belongs to the other addend, as in
        // (d - 1 + window - 1) / d, an addend still carries the rounding -1.
        const Expr* a = add->getLHS();
        const Expr* b = add->getRHS();
        auto matchesDivisor = [&](const Expr* lhs, const Expr* rhs) {
            return sameDivisor(lhs, divisor, context) || sameDivisor(rhs, divisor, context);
        };
        bool matches = sum && matchesDivisor(a, b);
        if (!matches) {
            if (const Expr* base = beforeMinusOne(b, context)) {
                matches = matchesDivisor(a, base);
            }
        }
        if (!matches) {
            if (const Expr* base = beforeMinusOne(a, context)) {
                matches = matchesDivisor(base, b);
            }
        }
        if (matches) {
            diag(division->getOperatorLoc(), "use CeilDiv from utils.h to avoid overflow in the rounding addition");
        }
    }
};

class SchedulerModule final : public ClangTidyModule {
public:
    void addCheckFactories(ClangTidyCheckFactories& factories) override {
        factories.registerCheck<CeilDivCheck>("tokenspeed-ceil-div");
    }
};

ClangTidyModuleRegistry::Add<SchedulerModule> registration("tokenspeed-scheduler", "Scheduler invariant checks");

}  // namespace
}  // namespace clang::tidy
