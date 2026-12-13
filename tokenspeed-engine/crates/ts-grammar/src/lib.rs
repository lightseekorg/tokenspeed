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

//! Constrained decoding on xgrammar's C++ core (RFC 0002, "Grammar"): the
//! tokenizer facts the data plane derives from the HF tokenizer, grammar
//! compilation, and the per-request matchers the control plane owns.
//!
//! xgrammar is built from the source release of the version the Python
//! package pins (`CMakeLists.txt`); its wheels ship no C++ library.

#![allow(unsafe_code)]

pub mod json_guard;
pub mod table;
mod thinking_budget;

use std::{fmt, sync::Arc};

pub use json_guard::{string_steps_of, JsonStringGuard};

use cxx::UniquePtr;

use thinking_budget::ThinkingBudget;

#[cxx::bridge(namespace = "ts_grammar")]
mod ffi {
    unsafe extern "C++" {
        include!("ts-grammar/cxx/facade.h");

        type TokenizerInfo;
        type Compiler;
        type Compiled;
        type Matcher;

        fn tokenizer_info_from_json(json: &str) -> Result<UniquePtr<TokenizerInfo>>;
        fn tokenizer_vocab_size(info: &TokenizerInfo) -> i32;

        fn new_compiler(info: &TokenizerInfo, max_threads: i32) -> Result<UniquePtr<Compiler>>;
        fn compile_json_schema(
            compiler: &Compiler,
            schema: &str,
            any_whitespace: bool,
        ) -> Result<UniquePtr<Compiled>>;
        fn compile_regex(compiler: &Compiler, regex: &str) -> Result<UniquePtr<Compiled>>;
        fn compile_ebnf(compiler: &Compiler, ebnf: &str) -> Result<UniquePtr<Compiled>>;
        fn compile_structural_tag(compiler: &Compiler, json: &str) -> Result<UniquePtr<Compiled>>;
        fn compiled_memory_size(compiled: &Compiled) -> usize;

        fn new_matcher(compiled: &Compiled, max_rollback_tokens: i32)
            -> Result<UniquePtr<Matcher>>;
        fn matcher_accept_token(matcher: Pin<&mut Matcher>, token: i32) -> bool;
        /// # Safety
        ///
        /// `data` must point to `rows * width` writable int32 values.
        unsafe fn matcher_fill_bitmask(
            matcher: Pin<&mut Matcher>,
            data: usize,
            rows: i64,
            width: i64,
            row: i32,
        ) -> Result<()>;
        /// # Safety
        ///
        /// `bitmask` must point to `draft_tokens.len() * width` writable
        /// int32 values.
        unsafe fn matcher_traverse_draft_tree(
            matcher: Pin<&mut Matcher>,
            next_node: &[i64],
            next_sibling: &[i64],
            draft_tokens: &[i64],
            bitmask: usize,
            width: i64,
        ) -> Result<()>;
        fn matcher_rollback(matcher: Pin<&mut Matcher>, num_tokens: i32) -> Result<()>;
        fn matcher_is_terminated(matcher: &Matcher) -> bool;
        fn matcher_stop_token_ids(matcher: &Matcher) -> Vec<i32>;
    }
}

/// An xgrammar failure: a grammar that does not compile, or a bad call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<cxx::Exception> for Error {
    fn from(error: cxx::Exception) -> Self {
        Self(error.what().to_owned())
    }
}

/// The vocabulary as xgrammar sees it, from the JSON the data plane
/// serializes (`TokenizerInfo.serialize_json`).
pub struct TokenizerInfo(UniquePtr<ffi::TokenizerInfo>);

// SAFETY: a tokenizer info is immutable once built.
unsafe impl Send for TokenizerInfo {}
// SAFETY: as above.
unsafe impl Sync for TokenizerInfo {}

impl TokenizerInfo {
    /// Parse serialized tokenizer info.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        Ok(Self(ffi::tokenizer_info_from_json(json)?))
    }

    /// Token ids in the vocabulary, the width a bitmask covers.
    pub fn vocab_size(&self) -> i32 {
        ffi::tokenizer_vocab_size(&self.0)
    }
}

/// What a request constrains its output to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrammarKind {
    /// A JSON schema (`json_schema`).
    JsonSchema,
    /// A regular expression (`regex`).
    Regex,
    /// An EBNF grammar (`ebnf`).
    Ebnf,
    /// A structural tag in xgrammar's JSON form (`structural_tag`).
    StructuralTag,
}

/// Compiles grammars against one vocabulary. Compiles may run on several
/// threads at once: xgrammar's compiler guards its own state.
pub struct Compiler(
    UniquePtr<ffi::Compiler>,
    /// The vocabulary's size, which a framed answer's guard must cover.
    i32,
);

// SAFETY: see the type's documentation.
unsafe impl Send for Compiler {}
// SAFETY: as above.
unsafe impl Sync for Compiler {}

impl Compiler {
    /// A compiler using up to `max_threads` threads per compile, with
    /// xgrammar's own cache off.
    pub fn new(info: &TokenizerInfo, max_threads: i32) -> Result<Self, Error> {
        Ok(Self(
            ffi::new_compiler(&info.0, max_threads)?,
            info.vocab_size(),
        ))
    }

    /// Compile one grammar. `any_whitespace` applies to JSON schemas.
    pub fn compile(
        &self,
        kind: GrammarKind,
        source: &str,
        any_whitespace: bool,
    ) -> Result<CompiledGrammar, Error> {
        let compiled = match kind {
            GrammarKind::JsonSchema => ffi::compile_json_schema(&self.0, source, any_whitespace),
            GrammarKind::Regex => ffi::compile_regex(&self.0, source),
            GrammarKind::Ebnf => ffi::compile_ebnf(&self.0, source),
            GrammarKind::StructuralTag => ffi::compile_structural_tag(&self.0, source),
        }?;
        Ok(CompiledGrammar(compiled, None))
    }

    /// The grammar of a framed JSON answer, a structural tag: its matchers
    /// keep protocol tokens out of JSON strings (`guard`, which must
    /// cover the compiler's vocabulary). `starts_in_json` when the grammar
    /// starts inside the answer's payload.
    pub fn compile_framed_answer(
        &self,
        tag: &str,
        starts_in_json: bool,
        guard: Arc<JsonStringGuard>,
    ) -> Result<CompiledGrammar, Error> {
        if guard.vocab_size() != self.1 as usize {
            return Err(Error(format!(
                "the JSON string guard covers {} tokens but the tokenizer info {}",
                guard.vocab_size(),
                self.1
            )));
        }
        Ok(CompiledGrammar(
            ffi::compile_structural_tag(&self.0, tag)?,
            Some(json_guard::Guard::new(guard, starts_in_json)),
        ))
    }
}

/// A compiled grammar; matchers share it.
pub struct CompiledGrammar(
    UniquePtr<ffi::Compiled>,
    /// The guard its matchers start with.
    Option<json_guard::Guard>,
);

// SAFETY: a compiled grammar is immutable; matchers only read it.
unsafe impl Send for CompiledGrammar {}
// SAFETY: as above.
unsafe impl Sync for CompiledGrammar {}

impl CompiledGrammar {
    /// xgrammar's estimate of the memory it holds.
    pub fn memory_size_bytes(&self) -> usize {
        ffi::compiled_memory_size(&self.0)
    }

    /// A fresh matcher at the grammar's start.
    pub fn matcher(&self, max_rollback_tokens: i32) -> Result<Matcher, Error> {
        Ok(Matcher(Kind::Grammar(
            ffi::new_matcher(&self.0, max_rollback_tokens)?,
            self.1.clone(),
        )))
    }
}

/// What a matcher follows.
enum Kind {
    /// An xgrammar grammar, with the guard of a framed JSON answer.
    Grammar(UniquePtr<ffi::Matcher>, Option<json_guard::Guard>),
    /// A thinking budget.
    Thinking(ThinkingBudget),
}

/// One request's progress through its grammar or thinking budget. Not
/// thread-safe: callers serialize access.
pub struct Matcher(Kind);

// SAFETY: a matcher has no thread affinity; access is serialized by its
// owner.
unsafe impl Send for Matcher {}

impl Matcher {
    /// Holds a thinking block to `limit` tokens, then allows only `close`.
    /// `implicit_close`, a token sequence, also ends the block but is never
    /// forced.
    pub fn thinking_budget(close: i32, implicit_close: &[i32], limit: u64) -> Result<Self, Error> {
        Ok(Self(Kind::Thinking(ThinkingBudget::new(
            close,
            implicit_close.to_vec(),
            limit,
        )?)))
    }

    /// Advance by one token; `false` if the grammar rejects it, leaving
    /// the matcher as it was.
    pub fn accept_token(&mut self, token: i32) -> bool {
        match &mut self.0 {
            Kind::Grammar(matcher, Some(guard)) => guard.accept_token(matcher.pin_mut(), token),
            Kind::Grammar(matcher, None) => ffi::matcher_accept_token(matcher.pin_mut(), token),
            Kind::Thinking(budget) => budget.accept_token(token),
        }
    }

    /// Write the tokens allowed next into row `row` of a `[rows, width]`
    /// int32 bitmask at `data`.
    ///
    /// # Safety
    ///
    /// `data` must point to `rows * width` writable int32 values.
    pub unsafe fn fill_bitmask(
        &mut self,
        data: usize,
        rows: i64,
        width: i64,
        row: i32,
    ) -> Result<(), Error> {
        match &mut self.0 {
            // SAFETY: the caller's contract.
            Kind::Grammar(matcher, Some(guard)) => unsafe {
                guard.fill_bitmask(matcher.pin_mut(), data, rows, width, row)
            },
            // SAFETY: the caller's contract.
            Kind::Grammar(matcher, None) => unsafe {
                Ok(ffi::matcher_fill_bitmask(
                    matcher.pin_mut(),
                    data,
                    rows,
                    width,
                    row,
                )?)
            },
            // SAFETY: the caller's contract.
            Kind::Thinking(budget) => unsafe {
                budget.fill_bitmask(data, rows, width, i64::from(row))
            },
        }
    }

    /// Fill one bitmask row per draft-tree node: row `k` holds the tokens
    /// allowed after the drafts on the path to node `k`; the walk stops at
    /// a rejected or ending draft. The matcher is left as it was.
    ///
    /// # Safety
    ///
    /// `bitmask` must point to `draft_tokens.len() * width` writable
    /// int32 values.
    pub unsafe fn traverse_draft_tree(
        &mut self,
        next_node: &[i64],
        next_sibling: &[i64],
        draft_tokens: &[i64],
        bitmask: usize,
        width: i64,
    ) -> Result<(), Error> {
        if let Kind::Grammar(matcher, None) = &mut self.0 {
            // SAFETY: the caller's contract.
            return unsafe {
                Ok(ffi::matcher_traverse_draft_tree(
                    matcher.pin_mut(),
                    next_node,
                    next_sibling,
                    draft_tokens,
                    bitmask,
                    width,
                )?)
            };
        }
        // xgrammar's walk cannot consult a guard or a budget.
        // SAFETY: the caller's contract.
        unsafe {
            json_guard::traverse_draft_tree(
                self,
                next_node,
                next_sibling,
                draft_tokens,
                bitmask,
                width,
            )
        }
    }

    /// Undo the last `num_tokens` accepted tokens.
    pub fn rollback(&mut self, num_tokens: i32) -> Result<(), Error> {
        match &mut self.0 {
            Kind::Grammar(matcher, Some(guard)) => guard.rollback(matcher.pin_mut(), num_tokens),
            Kind::Grammar(matcher, None) => {
                Ok(ffi::matcher_rollback(matcher.pin_mut(), num_tokens)?)
            }
            Kind::Thinking(budget) => budget.rollback(
                u64::try_from(num_tokens).map_err(|_| Error("a negative rollback".into()))?,
            ),
        }
    }

    /// The grammar accepted its stop token. A thinking budget never ends.
    pub fn is_terminated(&self) -> bool {
        match &self.0 {
            Kind::Grammar(matcher, _) => ffi::matcher_is_terminated(matcher),
            Kind::Thinking(_) => false,
        }
    }

    /// The tokens that end the grammar; none for a thinking budget.
    pub fn stop_token_ids(&self) -> Vec<i32> {
        match &self.0 {
            Kind::Grammar(matcher, _) => ffi::matcher_stop_token_ids(matcher),
            Kind::Thinking(_) => Vec::new(),
        }
    }
}
