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

//! A thinking budget as a matcher with no grammar behind it.
//!
//! The prompt opened a reasoning block; once the block holds `limit` tokens
//! the bitmask allows only the closer, so the closer is an ordinary sampled
//! token. The closer, or a token that implicitly ends the block (DeepSeek
//! V4.1's tool-block opener), latches the matcher open for good.

use crate::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThinkingBudget {
    close: i32,
    /// Ends the block too, but is never forced; empty when the model has none.
    implicit_close: Vec<i32>,
    limit: u64,
    /// Every accepted token, the closer included.
    accepted: Vec<i32>,
    /// Where the block ended in `accepted`: the index just past the token that
    /// ended it, or `None` while it is open.
    ended_at: Option<usize>,
}

impl ThinkingBudget {
    pub(crate) fn new(close: i32, implicit_close: Vec<i32>, limit: u64) -> Result<Self, Error> {
        if let Some(token) = Some(close)
            .into_iter()
            .chain(implicit_close.iter().copied())
            .find(|&t| t < 0)
        {
            return Err(Error(format!("the closing token {token} is negative")));
        }
        Ok(Self {
            close,
            implicit_close,
            limit,
            accepted: Vec::new(),
            ended_at: None,
        })
    }

    /// Tokens inside the block so far, the closer excluded.
    fn inside(&self) -> u64 {
        match self.ended_at {
            Some(end) if self.accepted[end - 1] == self.close => (end - 1) as u64,
            Some(end) => end as u64,
            None => self.accepted.len() as u64,
        }
    }

    fn exhausted(&self) -> bool {
        self.ended_at.is_none() && self.inside() >= self.limit
    }

    /// Whether the accepted tokens now end in the implicit closer.
    fn ends_in_implicit_closer(&self) -> bool {
        let k = self.implicit_close.len();
        k > 0 && self.accepted.ends_with(&self.implicit_close)
    }

    /// How much of the implicit closer the accepted tokens end in, short of
    /// all of it: the budget may run out in the middle of the opener, and the
    /// model must still be able to finish it.
    fn implicit_prefix(&self) -> Option<i32> {
        let k = self.implicit_close.len();
        (1..k)
            .rev()
            .find(|&p| self.accepted.ends_with(&self.implicit_close[..p]))
            .map(|p| self.implicit_close[p])
    }

    /// `false`, and no change, if the budget is spent and `token` is neither
    /// the closer nor what continues a started implicit closer.
    pub(crate) fn accept_token(&mut self, token: i32) -> bool {
        if self.ended_at.is_none()
            && self.exhausted()
            && token != self.close
            && self.implicit_prefix() != Some(token)
        {
            return false;
        }
        self.accepted.push(token);
        if self.ended_at.is_none() && (token == self.close || self.ends_in_implicit_closer()) {
            self.ended_at = Some(self.accepted.len());
        }
        true
    }

    pub(crate) fn rollback(&mut self, num_tokens: u64) -> Result<(), Error> {
        let num_tokens = usize::try_from(num_tokens)
            .ok()
            .filter(|&n| n <= self.accepted.len())
            .ok_or_else(|| Error("cannot roll back beyond the accepted tokens".into()))?;
        self.accepted.truncate(self.accepted.len() - num_tokens);
        if self.ended_at.is_some_and(|end| end > self.accepted.len()) {
            self.ended_at = None;
        }
        Ok(())
    }

    /// Every token, or only the closer once the budget is spent.
    ///
    /// # Safety
    ///
    /// `data` must point to `rows * width` writable int32 values.
    pub(crate) unsafe fn fill_bitmask(
        &self,
        data: usize,
        rows: i64,
        width: i64,
        row: i64,
    ) -> Result<(), Error> {
        if width <= 0 || !(0..rows).contains(&row) {
            return Err(Error(format!(
                "row {row} is outside a [{rows}, {width}] bitmask"
            )));
        }
        let word = usize::try_from(self.close / 32).expect("the closer is not negative");
        if self.exhausted() && word as i64 >= width {
            return Err(Error(format!(
                "the closing token {} is outside a bitmask of {width} words",
                self.close
            )));
        }
        // SAFETY: row `row` of the caller's `[rows, width]` bitmask.
        let row = unsafe {
            std::slice::from_raw_parts_mut(
                (data as *mut i32).add(row as usize * width as usize),
                width as usize,
            )
        };
        if self.exhausted() {
            row.fill(0);
            row[word] = 1i32 << (self.close % 32);
            if let Some(token) = self.implicit_prefix() {
                let word = usize::try_from(token / 32).expect("a token id is not negative");
                if (word as i64) < width {
                    row[word] |= 1i32 << (token % 32);
                }
            }
        } else {
            row.fill(-1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::Matcher;

    const CLOSE: i32 = 37;
    const WIDTH: i64 = 2;

    /// The token ids row 0 of a one-row, `WIDTH`-word bitmask allows.
    fn allowed(matcher: &mut Matcher) -> Vec<i32> {
        let mut mask = vec![0i32; WIDTH as usize];
        // SAFETY: one row of `WIDTH` words.
        unsafe {
            matcher
                .fill_bitmask(mask.as_mut_ptr() as usize, 1, WIDTH, 0)
                .unwrap()
        };
        (0..(WIDTH as i32 * 32))
            .filter(|&token| mask[token as usize / 32] >> (token % 32) & 1 == 1)
            .collect()
    }

    fn everything() -> Vec<i32> {
        (0..(WIDTH as i32 * 32)).collect()
    }

    #[test]
    fn a_budget_allows_everything_until_it_is_spent_then_only_the_closer() {
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 2).unwrap();
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.accept_token(5));
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.accept_token(6));
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        assert!(!matcher.accept_token(7));
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        assert!(matcher.accept_token(CLOSE));
        assert_eq!(allowed(&mut matcher), everything());
        assert!(!matcher.is_terminated());
        assert!(matcher.stop_token_ids().is_empty());
    }

    #[test]
    fn a_budget_of_zero_closes_at_the_first_token() {
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 0).unwrap();
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        assert!(matcher.accept_token(CLOSE));
        assert_eq!(allowed(&mut matcher), everything());
    }

    #[test]
    fn a_closer_before_the_budget_is_spent_latches() {
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 5).unwrap();
        assert!(matcher.accept_token(1));
        assert!(matcher.accept_token(CLOSE));
        for token in 0..20 {
            assert!(matcher.accept_token(token));
            assert_eq!(allowed(&mut matcher), everything());
        }
    }

    #[test]
    fn an_implicit_closer_ends_the_block_but_is_never_forced() {
        // DeepSeek V4.1 may go straight from thinking into a tool block; its
        // opener can be several tokens. What follows is not counted or bounded.
        const TOOL: [i32; 3] = [40, 41, 42];
        let mut matcher = Matcher::thinking_budget(CLOSE, &TOOL, 5).unwrap();
        assert!(matcher.accept_token(5));
        // A prefix of it is ordinary text, and a different token breaks the match.
        for token in [40, 41, 6, 7] {
            assert!(matcher.accept_token(token));
        }
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        // The budget runs out mid-opener: its continuation is allowed next to
        // the closer, so the opener is never cut in half.
        let mut mid = Matcher::thinking_budget(CLOSE, &TOOL, 2).unwrap();
        assert!(mid.accept_token(40));
        assert!(mid.accept_token(41));
        assert_eq!(allowed(&mut mid), [CLOSE, 42]);
        assert!(!mid.accept_token(7));
        assert!(mid.accept_token(42));
        for token in 0..10 {
            assert_eq!(allowed(&mut mid), everything());
            assert!(mid.accept_token(token));
        }
        // The budget is spent but the whole sequence still ends the block.
        let mut spent = Matcher::thinking_budget(CLOSE, &TOOL, 3).unwrap();
        for token in [40, 41] {
            assert!(spent.accept_token(token));
        }
        assert_eq!(allowed(&mut spent), everything());
        assert!(spent.accept_token(42));
        for token in 0..10 {
            assert_eq!(allowed(&mut spent), everything());
            assert!(spent.accept_token(token));
        }
        // Rolling back into the sequence reopens the block at its count: [40, 41]
        // is two tokens in, then [40] one, and two more spend the budget of 3.
        spent.rollback(11).unwrap();
        assert_eq!(allowed(&mut spent), everything());
        spent.rollback(1).unwrap();
        assert!(spent.accept_token(7));
        assert_eq!(allowed(&mut spent), everything());
        assert!(spent.accept_token(8));
        assert_eq!(allowed(&mut spent), [CLOSE]);
        assert!(Matcher::thinking_budget(CLOSE, &[40, -2], 1).is_err());
    }

    #[test]
    fn what_the_model_writes_around_the_opener_does_not_matter() {
        // The opener's "<" and ">" merge with their neighbours, so only the
        // inner tokens (here 40, 41) are matched. Whatever the model writes
        // after them (">", ">\n", ...) is the tool block's.
        const INNER: [i32; 2] = [40, 41];
        const EDGES: [i32; 3] = [30, 31, 32];
        for before in EDGES {
            for after in EDGES {
                let mut matcher = Matcher::thinking_budget(CLOSE, &INNER, 3).unwrap();
                assert!(matcher.accept_token(before));
                assert!(matcher.accept_token(INNER[0]));
                assert!(matcher.accept_token(INNER[1]));
                // Three tokens in, so the budget is spent, yet the block ended
                // at the inner pair: the closer is not forced onto the tool block.
                assert_eq!(allowed(&mut matcher), everything());
                assert!(matcher.accept_token(after));
                assert_eq!(allowed(&mut matcher), everything());
            }
        }
        // Spent right after the first inner token: the second is allowed next to
        // the closer, so the opener is not cut in half, and nothing else is.
        let mut cut = Matcher::thinking_budget(CLOSE, &INNER, 2).unwrap();
        assert!(cut.accept_token(30));
        assert!(cut.accept_token(INNER[0]));
        assert_eq!(allowed(&mut cut), [CLOSE, INNER[1]]);
    }

    #[test]
    fn a_single_token_implicit_closer_is_never_forced_once_the_budget_is_spent() {
        let mut spent = Matcher::thinking_budget(CLOSE, &[40], 1).unwrap();
        assert!(spent.accept_token(5));
        assert_eq!(allowed(&mut spent), [CLOSE]);
        assert!(!spent.accept_token(40));
    }

    #[test]
    fn a_rollback_returns_through_the_closer_and_the_block() {
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 2).unwrap();
        for token in [5, 6, CLOSE, 8, 9] {
            assert!(matcher.accept_token(token));
        }
        matcher.rollback(3).unwrap();
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        matcher.rollback(1).unwrap();
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.accept_token(6));
        assert_eq!(allowed(&mut matcher), [CLOSE]);
        matcher.rollback(2).unwrap();
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.rollback(1).is_err());
        assert!(matcher.rollback(-1).is_err());
        let mut other = Matcher::thinking_budget(CLOSE, &[], 1).unwrap();
        assert!(other.accept_token(5));
        assert!(other.rollback(2).is_err());
        assert_eq!(allowed(&mut other), [CLOSE]);
    }

    #[test]
    fn a_draft_walk_masks_each_position_by_its_own_count() {
        // Node k is masked by the drafts before it.
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 3).unwrap();
        assert!(matcher.accept_token(1));
        let draft_tokens = [0i64, 2, 3, i64::from(CLOSE)];
        let next_node = [1i64, 2, 3, -1];
        let next_sibling = [-1i64; 4];
        let mut mask = vec![0i32; 4 * WIDTH as usize];
        // SAFETY: four rows of `WIDTH` words.
        unsafe {
            matcher
                .traverse_draft_tree(
                    &next_node,
                    &next_sibling,
                    &draft_tokens,
                    mask.as_mut_ptr() as usize,
                    WIDTH,
                )
                .unwrap()
        };
        let row = |k: usize| -> Vec<i32> {
            (0..(WIDTH as i32 * 32))
                .filter(|&t| mask[k * WIDTH as usize + t as usize / 32] >> (t % 32) & 1 == 1)
                .collect()
        };
        assert_eq!(row(0), everything());
        assert_eq!(row(1), everything());
        assert_eq!(row(2), [CLOSE]);
        assert_eq!(row(3), everything());
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.accept_token(2));
        assert!(matcher.accept_token(3));
        assert_eq!(allowed(&mut matcher), [CLOSE]);
    }

    #[test]
    fn an_early_closer_in_a_draft_chain_releases_every_row_after_it_and_the_walk_leaves_the_budget()
    {
        // Two tokens before the closer and four after exceed the budget: no row
        // after the closer may narrow.
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 5).unwrap();
        assert!(matcher.accept_token(1));
        let draft_tokens = [0i64, 2, i64::from(CLOSE), 3, 4, 5, 6];
        let next_node = [1i64, 2, 3, 4, 5, 6, -1];
        let next_sibling = [-1i64; 7];
        let mut mask = vec![0i32; 7 * WIDTH as usize];
        // SAFETY: seven rows of `WIDTH` words.
        unsafe {
            matcher
                .traverse_draft_tree(
                    &next_node,
                    &next_sibling,
                    &draft_tokens,
                    mask.as_mut_ptr() as usize,
                    WIDTH,
                )
                .unwrap()
        };
        for k in 0..7usize {
            let row: Vec<i32> = (0..(WIDTH as i32 * 32))
                .filter(|&t| mask[k * WIDTH as usize + t as usize / 32] >> (t % 32) & 1 == 1)
                .collect();
            assert_eq!(row, everything(), "row {k}");
        }
        // The walk did not latch the committed state.
        assert_eq!(allowed(&mut matcher), everything());
        for token in [2, 3, 4, 5] {
            assert!(matcher.accept_token(token));
        }
        assert_eq!(allowed(&mut matcher), [CLOSE]);
    }

    #[test]
    fn a_rejected_draft_closer_leaves_the_budget_binding_after_the_rollback() {
        let mut matcher = Matcher::thinking_budget(CLOSE, &[], 3).unwrap();
        assert!(matcher.accept_token(1));
        assert!(matcher.accept_token(2));
        assert!(matcher.accept_token(CLOSE));
        matcher.rollback(1).unwrap();
        assert_eq!(allowed(&mut matcher), everything());
        assert!(matcher.accept_token(3));
        assert_eq!(allowed(&mut matcher), [CLOSE]);
    }

    #[test]
    fn a_closer_outside_the_bitmask_is_an_error_once_it_is_the_only_token() {
        let mut matcher = Matcher::thinking_budget(200, &[], 0).unwrap();
        let mut mask = vec![0i32; WIDTH as usize];
        // SAFETY: one row of `WIDTH` words.
        let result = unsafe { matcher.fill_bitmask(mask.as_mut_ptr() as usize, 1, WIDTH, 0) };
        assert!(result.is_err());
        assert!(Matcher::thinking_budget(-1, &[], 3).is_err());
    }
}
