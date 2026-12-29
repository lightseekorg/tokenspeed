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
#include "llvm/ADT/SmallVector.h"

namespace clang::tidy::tokenspeed {
namespace {

bool isPlainInteger(QualType type) {
    return !type->isDependentType() && type->isIntegerType() && !type->isBooleanType() && !type->isEnumeralType();
}

void collectNarrowMultiplies(const Expr* expr, const ASTContext& context,
                             llvm::SmallVectorImpl<const BinaryOperator*>& out) {
    expr = expr->IgnoreParenImpCasts();
    if (expr->isTypeDependent() || expr->isValueDependent()) return;
    if (!isPlainInteger(expr->getType()) || context.getIntWidth(expr->getType()) > 32) return;
    if (expr->isIntegerConstantExpr(context)) return;

    if (const auto* bin = dyn_cast<BinaryOperator>(expr)) {
        if (bin->getOpcode() == BO_Mul) {
            out.push_back(bin);
            return;
        }
        if (bin->getOpcode() == BO_Add || bin->getOpcode() == BO_Sub || bin->getOpcode() == BO_Div ||
            bin->getOpcode() == BO_Rem) {
            collectNarrowMultiplies(bin->getLHS(), context, out);
            collectNarrowMultiplies(bin->getRHS(), context, out);
        } else if (bin->getOpcode() == BO_Shr || bin->getOpcode() == BO_Shl) {
            collectNarrowMultiplies(bin->getLHS(), context, out);
        }
        return;
    }
    if (const auto* unary = dyn_cast<UnaryOperator>(expr)) {
        if (unary->getOpcode() == UO_Plus || unary->getOpcode() == UO_Minus) {
            collectNarrowMultiplies(unary->getSubExpr(), context, out);
        }
        return;
    }
    if (const auto* cond = dyn_cast<ConditionalOperator>(expr)) {
        collectNarrowMultiplies(cond->getTrueExpr(), context, out);
        collectNarrowMultiplies(cond->getFalseExpr(), context, out);
    }
}

class WidenBeforeMultiplyCheck final : public ClangTidyCheck {
public:
    using ClangTidyCheck::ClangTidyCheck;

    void registerMatchers(ast_matchers::MatchFinder* finder) override {
        using namespace ast_matchers;
        const auto in_scheduler = isExpansionInFileMatching("(^|/)tokenspeed-scheduler/(csrc|bindings)/");
        finder->addMatcher(implicitCastExpr(in_scheduler).bind("cast"), this);
        finder->addMatcher(binaryOperator(anyOf(hasOperatorName("+"), hasOperatorName("-"), hasOperatorName("+="),
                                                hasOperatorName("-=")),
                                          in_scheduler)
                               .bind("ptr_arith"),
                           this);
        finder->addMatcher(arraySubscriptExpr(in_scheduler).bind("subscript"), this);
    }

    void check(const ast_matchers::MatchFinder::MatchResult& result) override {
        const auto& context = *result.Context;
        const Expr* target = nullptr;
        unsigned target_width = 0;

        if (const auto* cast = result.Nodes.getNodeAs<ImplicitCastExpr>("cast")) {
            if (cast->getCastKind() != CK_IntegralCast) return;
            const QualType from = cast->getSubExpr()->getType();
            const QualType to = cast->getType();
            if (!isPlainInteger(from) || !isPlainInteger(to)) return;
            const unsigned from_width = context.getIntWidth(from);
            const unsigned to_width = context.getIntWidth(to);
            if (from_width > 32 || to_width <= from_width) return;
            target = cast->getSubExpr();
            target_width = to_width;
        } else if (const auto* bin = result.Nodes.getNodeAs<BinaryOperator>("ptr_arith")) {
            const Expr* lhs = bin->getLHS();
            const Expr* rhs = bin->getRHS();
            if (lhs->getType()->isDependentType() || rhs->getType()->isDependentType()) return;
            if (lhs->getType()->isPointerType() && isPlainInteger(rhs->getType())) {
                target = rhs;
                target_width = static_cast<unsigned>(context.getTypeSize(lhs->getType()));
            } else if (bin->getOpcode() == BO_Add && rhs->getType()->isPointerType() &&
                       isPlainInteger(lhs->getType())) {
                target = lhs;
                target_width = static_cast<unsigned>(context.getTypeSize(rhs->getType()));
            } else {
                return;
            }
        } else if (const auto* sub = result.Nodes.getNodeAs<ArraySubscriptExpr>("subscript")) {
            const Expr* base = sub->getBase();
            const Expr* idx = sub->getIdx();
            if (base->getType()->isDependentType() || idx->getType()->isDependentType()) return;
            if (!base->getType()->isPointerType() || !isPlainInteger(idx->getType())) return;
            target = idx;
            target_width = static_cast<unsigned>(context.getTypeSize(base->getType()));
        } else {
            return;
        }

        if (context.getIntWidth(target->getType()) >= target_width) return;

        llvm::SmallVector<const BinaryOperator*, 2> multiplies;
        collectNarrowMultiplies(target, context, multiplies);
        for (const BinaryOperator* mul : multiplies) {
            diag(mul->getOperatorLoc(),
                 "widen a factor to a 64-bit integer before multiplying to avoid 32-bit overflow");
        }
    }
};

}  // namespace

void registerWidenBeforeMultiplyCheck(ClangTidyCheckFactories& factories) {
    factories.registerCheck<WidenBeforeMultiplyCheck>("tokenspeed-widen-before-multiply");
}

}  // namespace clang::tidy::tokenspeed
