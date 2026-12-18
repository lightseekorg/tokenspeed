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

#include "checks.h"
#include "clang-tidy/ClangTidyCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "llvm/ADT/SmallVector.h"

namespace clang::tidy::tokenspeed {
namespace {

bool isPointerKeyedUnorderedContainer(QualType type, bool unwrap_pointer) {
    if (type.isNull()) return false;
    type = type.getNonReferenceType();
    if (unwrap_pointer && type->isPointerType()) {
        type = type->getPointeeType();
    }
    if (type.isNull() || type->isDependentType()) return false;
    type = type.getCanonicalType().getUnqualifiedType();
    const auto* spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(type->getAsCXXRecordDecl());
    if (spec == nullptr || !spec->isInStdNamespace()) return false;
    const llvm::StringRef name = spec->getName();
    if (name != "unordered_map" && name != "unordered_set" && name != "unordered_multimap" &&
        name != "unordered_multiset") {
        return false;
    }
    const TemplateArgumentList& args = spec->getTemplateArgs();
    if (args.size() < 1 || args[0].getKind() != TemplateArgument::Type) return false;
    const QualType key_type = args[0].getAsType();
    if (key_type.isNull() || key_type->isDependentType()) return false;
    return key_type.getCanonicalType()->isPointerType();
}

bool refersToImplicitRangeVar(const Expr* expr) {
    if (expr == nullptr) return false;
    const auto* ref = dyn_cast<DeclRefExpr>(expr->IgnoreParenImpCasts());
    if (ref == nullptr) return false;
    const auto* var = dyn_cast_or_null<VarDecl>(ref->getDecl());
    return var != nullptr && var->isImplicit();
}

bool isInsideStdNamespace(const DeclContext* context) {
    for (; context != nullptr; context = context->getParent()) {
        if (const auto* ns = dyn_cast<NamespaceDecl>(context); ns != nullptr && ns->isStdNamespace()) {
            return true;
        }
    }
    return false;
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

bool isNonIteratingRangesCpo(llvm::StringRef name) {
    return name == "empty" || name == "size" || name == "ssize" || name == "end" || name == "cend" || name == "data" ||
           name == "cdata" || name == "swap" || name == "distance" || name == "iter_move" || name == "iter_swap" ||
           name == "advance" || name == "next" || name == "prev" || name == "single" || name == "repeat" ||
           name == "iota" || name == "clamp" || name == "construct_at" || name == "destroy_at";
}

bool isTwoRangeRangesCpo(llvm::StringRef name) {
    return name == "equal" || name == "mismatch" || name == "is_permutation" || name == "lexicographical_compare" ||
           name == "search" || name == "find_end" || name == "find_first_of" || name == "starts_with" ||
           name == "ends_with" || name == "contains_subrange" || name == "includes" || name == "merge" ||
           name == "set_union" || name == "set_intersection" || name == "set_difference" ||
           name == "set_symmetric_difference" || name == "transform" || name == "swap_ranges" ||
           name == "uninitialized_copy" || name == "uninitialized_move";
}

bool isRangePlusPatternCpo(llvm::StringRef name) {
    return name == "split" || name == "lazy_split" || name == "join_with";
}

bool isMultiRangeRangesCpo(llvm::StringRef name) {
    return name == "zip" || name == "zip_transform" || name == "cartesian_product" || name == "concat";
}

bool isTwoValueMinMaxCall(llvm::StringRef name, const CXXOperatorCallExpr* call) {
    if (name != "min" && name != "max" && name != "minmax") return false;
    const FunctionDecl* callee = call->getDirectCallee();
    if (callee == nullptr || callee->getNumParams() < 2) return false;
    const QualType first_raw = callee->getParamDecl(0)->getType();
    const QualType second_raw = callee->getParamDecl(1)->getType();
    if (first_raw.isNull() || second_raw.isNull() || first_raw->isDependentType() || second_raw->isDependentType()) {
        return false;
    }
    const QualType first = first_raw.getNonReferenceType().getCanonicalType().getUnqualifiedType();
    const QualType second = second_raw.getNonReferenceType().getCanonicalType().getUnqualifiedType();
    return first == second;
}

QualType findValueTypeTypedef(const CXXRecordDecl* record) {
    if (record == nullptr || !record->hasDefinition()) return {};
    for (const Decl* decl : record->decls()) {
        if (const auto* td = dyn_cast<TypedefNameDecl>(decl)) {
            if (td->getIdentifier() != nullptr && td->getName() == "value_type") {
                return td->getUnderlyingType().getCanonicalType().getUnqualifiedType();
            }
        }
    }
    for (const CXXBaseSpecifier& base : record->bases()) {
        if (const QualType found = findValueTypeTypedef(base.getType()->getAsCXXRecordDecl()); !found.isNull()) {
            return found;
        }
    }
    return {};
}

QualType findElementTypeFromBegin(const CXXRecordDecl* record) {
    if (record == nullptr || !record->hasDefinition()) return {};
    for (const CXXMethodDecl* method : record->methods()) {
        if (method->getIdentifier() == nullptr || method->getName() != "begin" || method->getNumParams() != 0) {
            continue;
        }
        const QualType ret = method->getReturnType().getNonReferenceType().getCanonicalType();
        if (ret->isPointerType()) {
            return ret->getPointeeType().getCanonicalType().getUnqualifiedType();
        }
        if (const QualType value_type = findValueTypeTypedef(ret->getAsCXXRecordDecl()); !value_type.isNull()) {
            return value_type;
        }
    }
    for (const CXXBaseSpecifier& base : record->bases()) {
        if (const QualType found = findElementTypeFromBegin(base.getType()->getAsCXXRecordDecl()); !found.isNull()) {
            return found;
        }
    }
    return {};
}

QualType getRangeElementType(QualType range_type, unsigned depth = 0) {
    if (range_type.isNull() || range_type->isDependentType() || depth >= 16) return {};
    range_type = range_type.getNonReferenceType().getCanonicalType().getUnqualifiedType();
    if (const auto* array_type = dyn_cast<ArrayType>(range_type.getTypePtr())) {
        return array_type->getElementType().getCanonicalType().getUnqualifiedType();
    }
    const CXXRecordDecl* record = range_type->getAsCXXRecordDecl();
    if (record == nullptr) return {};
    if (const auto* spec = dyn_cast<ClassTemplateSpecializationDecl>(record);
        spec != nullptr && isInStdRangesNamespace(spec->getDeclContext()) && spec->getIdentifier() != nullptr) {
        const llvm::StringRef name = spec->getName();
        const TemplateArgumentList& args = spec->getTemplateArgs();
        if ((name == "ref_view" || name == "owning_view" || name == "take_view" || name == "drop_view" ||
             name == "filter_view" || name == "reverse_view" || name == "take_while_view" ||
             name == "drop_while_view" || name == "common_view") &&
            args.size() >= 1 && args[0].getKind() == TemplateArgument::Type) {
            return getRangeElementType(args[0].getAsType(), depth + 1);
        }
        if ((name == "join_view" || name == "join_with_view") && args.size() >= 1 &&
            args[0].getKind() == TemplateArgument::Type) {
            return getRangeElementType(getRangeElementType(args[0].getAsType(), depth + 1), depth + 1);
        }
    }
    if (!record->hasDefinition()) return {};
    if (const QualType value_type = findValueTypeTypedef(record); !value_type.isNull()) {
        return value_type;
    }
    return findElementTypeFromBegin(record);
}

enum class ViewCheckResult { kNotAStandardView, kClean, kTraversesPointerUnordered };

bool isStandardViewSpec(const ClassTemplateSpecializationDecl* spec) {
    if (spec == nullptr || !isInStdRangesNamespace(spec->getDeclContext()) || spec->getIdentifier() == nullptr) {
        return false;
    }
    const llvm::StringRef name = spec->getName();
    return name == "ref_view" || name == "owning_view" || name.ends_with("_view");
}

ViewCheckResult checkStandardViewType(QualType type, unsigned depth = 0);

bool templateArgTraversesPointerUnordered(const TemplateArgument& arg, unsigned depth) {
    if (arg.getKind() == TemplateArgument::Pack) {
        for (const TemplateArgument& elem : arg.pack_elements()) {
            if (templateArgTraversesPointerUnordered(elem, depth)) return true;
        }
        return false;
    }
    if (arg.getKind() != TemplateArgument::Type) return false;
    const QualType arg_type = arg.getAsType();
    return isPointerKeyedUnorderedContainer(arg_type, /*unwrap_pointer=*/false) ||
           checkStandardViewType(arg_type, depth + 1) == ViewCheckResult::kTraversesPointerUnordered;
}

ViewCheckResult checkStandardViewType(QualType type, unsigned depth) {
    if (type.isNull() || type->isDependentType() || depth >= 16) return ViewCheckResult::kNotAStandardView;
    type = type.getNonReferenceType().getCanonicalType().getUnqualifiedType();
    const auto* spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(type->getAsCXXRecordDecl());
    if (!isStandardViewSpec(spec)) return ViewCheckResult::kNotAStandardView;

    const llvm::StringRef name = spec->getName();
    if (name == "single_view" || name == "repeat_view" || name == "empty_view" || name == "iota_view") {
        return ViewCheckResult::kClean;
    }
    const TemplateArgumentList& args = spec->getTemplateArgs();
    if (name == "ref_view" || name == "owning_view") {
        if (args.size() >= 1 && args[0].getKind() == TemplateArgument::Type &&
            isPointerKeyedUnorderedContainer(args[0].getAsType(), /*unwrap_pointer=*/false)) {
            return ViewCheckResult::kTraversesPointerUnordered;
        }
        return ViewCheckResult::kClean;
    }
    if ((name == "join_view" || name == "join_with_view") && args.size() >= 1 &&
        args[0].getKind() == TemplateArgument::Type) {
        if (isPointerKeyedUnorderedContainer(getRangeElementType(args[0].getAsType()), /*unwrap_pointer=*/false)) {
            return ViewCheckResult::kTraversesPointerUnordered;
        }
    }
    for (unsigned i = 0; i < args.size(); ++i) {
        if (templateArgTraversesPointerUnordered(args[i], depth)) {
            return ViewCheckResult::kTraversesPointerUnordered;
        }
    }
    return ViewCheckResult::kClean;
}

bool hasCallOperator(const CXXRecordDecl* record) {
    if (record == nullptr || !record->hasDefinition()) return false;
    for (const CXXMethodDecl* method : record->methods()) {
        if (method->getOverloadedOperator() == OO_Call) return true;
    }
    for (const Decl* decl : record->decls()) {
        if (const auto* tmpl = dyn_cast<FunctionTemplateDecl>(decl)) {
            if (const FunctionDecl* fn = tmpl->getTemplatedDecl();
                fn != nullptr && fn->getOverloadedOperator() == OO_Call) {
                return true;
            }
        }
    }
    for (const CXXBaseSpecifier& base : record->bases()) {
        if (hasCallOperator(base.getType()->getAsCXXRecordDecl())) return true;
    }
    return false;
}

bool isStandardAdaptorClosureType(QualType type) {
    if (type.isNull() || type->isDependentType()) return false;
    type = type.getNonReferenceType().getCanonicalType().getUnqualifiedType();
    const CXXRecordDecl* record = type->getAsCXXRecordDecl();
    if (record == nullptr || !isInStdRangesNamespace(record->getDeclContext())) return false;
    return hasCallOperator(record);
}

bool isSingleValueDelimiter(llvm::StringRef cpo_name, const Expr* range_arg, const Expr* pattern_arg) {
    if (range_arg == nullptr || pattern_arg == nullptr) return false;
    if (range_arg->isTypeDependent() || pattern_arg->isTypeDependent()) return false;
    QualType elem_type = getRangeElementType(range_arg->getType());
    if (cpo_name == "join_with") {
        elem_type = getRangeElementType(elem_type);
    }
    if (elem_type.isNull()) return false;
    const QualType pattern_type = pattern_arg->getType().getNonReferenceType().getCanonicalType().getUnqualifiedType();
    return elem_type == pattern_type;
}

const Expr* unwrapExpr(const Expr* expr) {
    while (expr != nullptr) {
        const Expr* next = expr->IgnoreParenCasts()->IgnoreImplicit();
        if (const auto* ctor = dyn_cast<CXXConstructExpr>(next); ctor != nullptr && ctor->getNumArgs() == 1 &&
                                                                 ctor->getConstructor() != nullptr &&
                                                                 ctor->getConstructor()->isCopyOrMoveConstructor()) {
            next = ctor->getArg(0);
        }
        if (next == expr) break;
        expr = next;
    }
    return expr;
}

const VarDecl* resolveStdRangesCpoVar(const Expr* expr, unsigned depth = 0) {
    if (expr == nullptr || depth >= 8) return nullptr;
    expr = unwrapExpr(expr);
    const auto* ref = dyn_cast_or_null<DeclRefExpr>(expr);
    if (ref == nullptr) return nullptr;
    const auto* var = dyn_cast_or_null<VarDecl>(ref->getDecl());
    if (var == nullptr) return nullptr;
    if (isInStdRangesNamespace(var->getDeclContext())) return var;
    if (const Expr* init = var->getInit()) {
        return resolveStdRangesCpoVar(init, depth + 1);
    }
    return nullptr;
}

struct BoundPattern {
    llvm::StringRef name;
    const Expr* pattern{nullptr};
};

struct AdaptorInfo {
    bool is_std_adaptor{false};
    bool flattens_inner_range{false};
    llvm::SmallVector<BoundPattern, 2> bound_patterns;
};

AdaptorInfo resolveStandardAdaptor(const Expr* expr, unsigned depth = 0) {
    AdaptorInfo info;
    if (expr == nullptr || depth >= 8) return info;
    expr = unwrapExpr(expr);
    if (expr == nullptr) return info;

    if (const auto* ref = dyn_cast<DeclRefExpr>(expr)) {
        const auto* var = dyn_cast_or_null<VarDecl>(ref->getDecl());
        if (var == nullptr) return info;
        if (isInStdRangesNamespace(var->getDeclContext())) {
            if (var->getIdentifier() != nullptr && !isNonIteratingRangesCpo(var->getName())) {
                info.is_std_adaptor = true;
                info.flattens_inner_range = var->getName() == "join" || var->getName() == "join_with";
            }
            return info;
        }
        if (!isStandardAdaptorClosureType(var->getType())) return info;
        if (const Expr* init = var->getInit()) {
            return resolveStandardAdaptor(init, depth + 1);
        }
        return info;
    }

    if (const auto* op = dyn_cast<CXXOperatorCallExpr>(expr)) {
        if (op->getOperator() == OO_Call && op->getNumArgs() >= 1) {
            if (!isStandardAdaptorClosureType(op->getType())) return info;
            const VarDecl* var = resolveStdRangesCpoVar(op->getArg(0));
            if (var != nullptr && var->getIdentifier() != nullptr) {
                const llvm::StringRef name = var->getName();
                if (isNonIteratingRangesCpo(name)) return info;
                info.is_std_adaptor = true;
                info.flattens_inner_range = name == "join" || name == "join_with";
                if (isRangePlusPatternCpo(name) && op->getNumArgs() == 2) {
                    info.bound_patterns.push_back(BoundPattern{name, op->getArg(1)});
                }
                return info;
            }
        } else if (op->getOperator() == OO_Pipe && op->getNumArgs() == 2) {
            if (!isStandardAdaptorClosureType(op->getType())) return info;
            const AdaptorInfo lhs = resolveStandardAdaptor(op->getArg(0), depth + 1);
            const AdaptorInfo rhs = resolveStandardAdaptor(op->getArg(1), depth + 1);
            if (lhs.is_std_adaptor && rhs.is_std_adaptor) {
                info.is_std_adaptor = true;
                info.flattens_inner_range = lhs.flattens_inner_range || rhs.flattens_inner_range;
                info.bound_patterns.append(lhs.bound_patterns.begin(), lhs.bound_patterns.end());
                info.bound_patterns.append(rhs.bound_patterns.begin(), rhs.bound_patterns.end());
                return info;
            }
        }
    }
    return info;
}

class PointerUnorderedIterationCheck final : public ClangTidyCheck {
public:
    using ClangTidyCheck::ClangTidyCheck;

    void registerMatchers(ast_matchers::MatchFinder* finder) override {
        using namespace ast_matchers;
        const auto in_scheduler = isExpansionInFileMatching("(^|/)tokenspeed-scheduler/(csrc|bindings)/");
        finder->addMatcher(cxxForRangeStmt(in_scheduler).bind("for_range"), this);
        finder->addMatcher(
            cxxMemberCallExpr(callee(cxxMethodDecl(hasAnyName("begin", "cbegin"))), in_scheduler).bind("member_begin"),
            this);
        finder->addMatcher(callExpr(callee(functionDecl(isInStdNamespace(), hasAnyName("begin", "cbegin"))),
                                    argumentCountIs(1), in_scheduler)
                               .bind("std_begin"),
                           this);
        finder->addMatcher(cxxOperatorCallExpr(hasOverloadedOperatorName("()"), in_scheduler).bind("ranges_cpo"), this);
        finder->addMatcher(cxxOperatorCallExpr(hasOverloadedOperatorName("|"), in_scheduler).bind("ranges_pipe"), this);
    }

    void check(const ast_matchers::MatchFinder::MatchResult& result) override {
        constexpr const char* kMessage =
            "iterating over a pointer-keyed unordered container depends on heap address order; "
            "iterate in a deterministic order or suppress with NOLINTNEXTLINE if order-independent";

        auto checkAdaptorApplication = [&](SourceLocation loc, const Expr* range_expr, const AdaptorInfo& adaptor,
                                           QualType result_type) {
            if (range_expr == nullptr || range_expr->isTypeDependent() || refersToImplicitRangeVar(range_expr)) {
                return;
            }
            const ViewCheckResult view_result = checkStandardViewType(result_type);
            if (view_result == ViewCheckResult::kTraversesPointerUnordered) {
                if (checkStandardViewType(range_expr->getType()) != ViewCheckResult::kTraversesPointerUnordered) {
                    diag(loc, kMessage);
                }
                return;
            }
            if (view_result == ViewCheckResult::kClean) {
                return;
            }
            if (isPointerKeyedUnorderedContainer(range_expr->getType(), /*unwrap_pointer=*/false)) {
                diag(loc, kMessage);
                return;
            }
            if (adaptor.flattens_inner_range &&
                isPointerKeyedUnorderedContainer(getRangeElementType(range_expr->getType()),
                                                 /*unwrap_pointer=*/false)) {
                diag(loc, kMessage);
                return;
            }
            for (const BoundPattern& bound : adaptor.bound_patterns) {
                if (bound.pattern == nullptr || bound.pattern->isTypeDependent() ||
                    refersToImplicitRangeVar(bound.pattern)) {
                    continue;
                }
                if (isPointerKeyedUnorderedContainer(bound.pattern->getType(), /*unwrap_pointer=*/false) &&
                    !isSingleValueDelimiter(bound.name, range_expr, bound.pattern)) {
                    diag(loc, kMessage);
                    return;
                }
            }
        };

        if (const auto* stmt = result.Nodes.getNodeAs<CXXForRangeStmt>("for_range")) {
            const Expr* range = stmt->getRangeInit();
            if (range == nullptr || range->isTypeDependent()) return;
            if (isPointerKeyedUnorderedContainer(range->getType(), /*unwrap_pointer=*/false)) {
                diag(stmt->getForLoc(), kMessage);
            }
            return;
        }
        if (const auto* call = result.Nodes.getNodeAs<CXXMemberCallExpr>("member_begin")) {
            const Expr* object = call->getImplicitObjectArgument();
            if (object == nullptr || object->isTypeDependent() || refersToImplicitRangeVar(object)) return;
            if (isPointerKeyedUnorderedContainer(object->getType(), /*unwrap_pointer=*/true)) {
                diag(call->getExprLoc(), kMessage);
            }
            return;
        }
        if (const auto* call = result.Nodes.getNodeAs<CallExpr>("std_begin")) {
            const Expr* arg = call->getArg(0);
            if (arg == nullptr || arg->isTypeDependent() || refersToImplicitRangeVar(arg)) return;
            if (isPointerKeyedUnorderedContainer(arg->getType(), /*unwrap_pointer=*/false)) {
                diag(call->getExprLoc(), kMessage);
            }
            return;
        }
        auto checkStandardViewCall = [&](const CXXOperatorCallExpr* call) -> bool {
            const FunctionDecl* callee = call->getDirectCallee();
            if (callee == nullptr || !isInsideStdNamespace(callee->getDeclContext())) return false;
            const ViewCheckResult view_result = checkStandardViewType(call->getType());
            if (view_result == ViewCheckResult::kNotAStandardView) return false;
            if (view_result == ViewCheckResult::kTraversesPointerUnordered) {
                bool already_diagnosed = false;
                for (unsigned i = 0; i < call->getNumArgs(); ++i) {
                    const Expr* arg = call->getArg(i);
                    if (arg != nullptr && !arg->isTypeDependent() &&
                        checkStandardViewType(arg->getType()) == ViewCheckResult::kTraversesPointerUnordered) {
                        already_diagnosed = true;
                        break;
                    }
                }
                if (!already_diagnosed) {
                    diag(call->getExprLoc(), kMessage);
                }
            }
            return true;
        };

        if (const auto* call = result.Nodes.getNodeAs<CXXOperatorCallExpr>("ranges_pipe")) {
            if (call->getNumArgs() != 2) return;
            if (checkStandardViewCall(call)) return;
            const AdaptorInfo rhs = resolveStandardAdaptor(call->getArg(1));
            if (!rhs.is_std_adaptor) return;
            if (resolveStandardAdaptor(call->getArg(0)).is_std_adaptor) return;
            checkAdaptorApplication(call->getExprLoc(), call->getArg(0), rhs, call->getType());
            return;
        }
        if (const auto* call = result.Nodes.getNodeAs<CXXOperatorCallExpr>("ranges_cpo")) {
            if (call->getNumArgs() < 2) return;
            if (checkStandardViewCall(call)) return;
            const VarDecl* var = resolveStdRangesCpoVar(call->getArg(0));
            if (var != nullptr) {
                if (var->getIdentifier() == nullptr) return;
                const llvm::StringRef name = var->getName();
                if (isNonIteratingRangesCpo(name) || isTwoValueMinMaxCall(name, call)) return;
                if (isRangePlusPatternCpo(name) && call->getNumArgs() < 3) return;
                const ViewCheckResult view_result = checkStandardViewType(call->getType());
                if (view_result == ViewCheckResult::kTraversesPointerUnordered) {
                    if (checkStandardViewType(call->getArg(1)->getType()) !=
                        ViewCheckResult::kTraversesPointerUnordered) {
                        diag(call->getExprLoc(), kMessage);
                    }
                    return;
                }
                if (view_result == ViewCheckResult::kClean) {
                    return;
                }
                if (name == "join" || name == "join_with") {
                    const Expr* range_arg = call->getArg(1);
                    if (range_arg != nullptr && !range_arg->isTypeDependent() &&
                        isPointerKeyedUnorderedContainer(getRangeElementType(range_arg->getType()),
                                                         /*unwrap_pointer=*/false)) {
                        diag(call->getExprLoc(), kMessage);
                        return;
                    }
                }
                unsigned max_range_arg = 1u;
                if (isMultiRangeRangesCpo(name)) {
                    max_range_arg = call->getNumArgs() - 1;
                } else if (isTwoRangeRangesCpo(name)) {
                    max_range_arg = 2u;
                } else if (isRangePlusPatternCpo(name) && call->getNumArgs() >= 3 &&
                           !isSingleValueDelimiter(name, call->getArg(1), call->getArg(2))) {
                    max_range_arg = 2u;
                }
                const unsigned end_arg = std::min(call->getNumArgs(), max_range_arg + 1);
                for (unsigned i = 1; i < end_arg; ++i) {
                    const Expr* arg = call->getArg(i);
                    if (arg == nullptr || arg->isTypeDependent() || refersToImplicitRangeVar(arg)) continue;
                    if (isPointerKeyedUnorderedContainer(arg->getType(), /*unwrap_pointer=*/false)) {
                        diag(call->getExprLoc(), kMessage);
                        break;
                    }
                }
                return;
            }
            const AdaptorInfo adaptor = resolveStandardAdaptor(call->getArg(0));
            if (adaptor.is_std_adaptor) {
                checkAdaptorApplication(call->getExprLoc(), call->getArg(1), adaptor, call->getType());
            }
        }
    }
};

}  // namespace

void registerPointerUnorderedIterationCheck(ClangTidyCheckFactories& factories) {
    factories.registerCheck<PointerUnorderedIterationCheck>("tokenspeed-pointer-unordered-iteration");
}

}  // namespace clang::tidy::tokenspeed
