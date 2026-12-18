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

#include "checks.h"
#include "clang-tidy/ClangTidyCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Expr.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"

namespace clang::tidy::tokenspeed {
namespace {

bool isPlainInteger(QualType type) {
    return !type->isDependentType() && type->isIntegerType() && !type->isBooleanType() && !type->isEnumeralType();
}

bool constantFitsInTarget(const Expr* expr, QualType target, const ASTContext& context) {
    if (expr->isTypeDependent() || expr->isValueDependent()) return false;
    const std::optional<llvm::APSInt> value = expr->getIntegerConstantExpr(context);
    if (!value) return false;
    const unsigned target_bits = context.getIntWidth(target);
    if (target->isSignedIntegerType()) {
        if (value->isUnsigned()) {
            return target_bits > 1 && value->isIntN(target_bits - 1);
        }
        return value->isSignedIntN(target_bits);
    }
    return !value->isNegative() && value->isIntN(target_bits);
}

bool compoundResultAlwaysFits(const CompoundAssignOperator* op, QualType lhs_type, QualType compute_type) {
    if (op->getOpcode() == BO_AndAssign) {
        // An unsigned LHS zero-extends, so masking can only clear bits; a signed
        // LHS sign-extends negative values into the wider upper bits.
        return lhs_type->isUnsignedIntegerType();
    }
    if (op->getOpcode() == BO_RemAssign) {
        // C++ remainder keeps the dividend's sign and bounds |a % b| <= |a|,
        // unless a signed LHS converts to an unsigned wider type.
        return lhs_type->isUnsignedIntegerType() || compute_type->isSignedIntegerType();
    }
    return false;
}

class ImplicitNarrowingCheck final : public ClangTidyCheck {
public:
    using ClangTidyCheck::ClangTidyCheck;

    void registerMatchers(ast_matchers::MatchFinder* finder) override {
        using namespace ast_matchers;
        const auto in_scheduler = isExpansionInFileMatching("(^|/)tokenspeed-scheduler/(csrc|bindings)/");
        finder->addMatcher(implicitCastExpr(in_scheduler).bind("cast"), this);
        finder->addMatcher(binaryOperator(in_scheduler).bind("binop"), this);
    }

    void check(const ast_matchers::MatchFinder::MatchResult& result) override {
        const auto& context = *result.Context;
        if (const auto* cast = result.Nodes.getNodeAs<ImplicitCastExpr>("cast")) {
            if (cast->getCastKind() != CK_IntegralCast || cast->isPartOfExplicitCast()) return;
            const Expr* sub = cast->getSubExpr();
            const QualType from = sub->getType();
            const QualType to = cast->getType();
            if (!isPlainInteger(from) || !isPlainInteger(to)) return;
            if (context.getIntWidth(from) <= 32 || context.getIntWidth(to) > 32) return;
            if (constantFitsInTarget(sub, to, context)) return;
            diag(cast->getExprLoc(),
                 "implicit narrowing from %0 to %1; validate the value against the destination range before casting")
                << from << to;
            return;
        }

        if (const auto* op =
                dyn_cast_or_null<CompoundAssignOperator>(result.Nodes.getNodeAs<BinaryOperator>("binop"))) {
            const QualType lhs_type = op->getType();
            const QualType compute_type = op->getComputationResultType();
            if (!isPlainInteger(lhs_type) || !isPlainInteger(compute_type)) return;
            if (context.getIntWidth(compute_type) <= 32 || context.getIntWidth(lhs_type) > 32) return;
            if (compoundResultAlwaysFits(op, lhs_type, compute_type)) return;
            diag(op->getOperatorLoc(), "compound assignment implicitly narrows %0 to %1; validate the range explicitly")
                << compute_type << lhs_type;
        }
    }
};

}  // namespace

void registerImplicitNarrowingCheck(ClangTidyCheckFactories& factories) {
    factories.registerCheck<ImplicitNarrowingCheck>("tokenspeed-implicit-narrowing");
}

}  // namespace clang::tidy::tokenspeed
