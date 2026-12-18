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

//! One timeout for business evidence, progress and native forward checks.

use std::time::Duration;

pub(crate) fn parse_timeout(value: Option<&str>) -> Result<Duration, String> {
    let Some(value) = value else {
        return Ok(Duration::from_secs(10));
    };
    let invalid =
        || "TOKENSPEED_HEALTH_TIMEOUT_MS must be an integer between 1 and 45000".to_owned();
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid());
    }
    let millis = value.parse::<u64>().map_err(|_| invalid())?;
    if millis == 0 || millis > 45_000 {
        return Err(invalid());
    }
    let duration = Duration::from_millis(millis);
    if std::time::Instant::now().checked_add(duration).is_none() {
        return Err("TOKENSPEED_HEALTH_TIMEOUT_MS exceeds the monotonic clock range".to_owned());
    }
    Ok(duration)
}

#[cfg(test)]
mod tests {
    use super::parse_timeout;
    use std::time::Duration;

    #[test]
    fn absent_timeout_uses_ten_seconds() {
        assert_eq!(parse_timeout(None).unwrap(), Duration::from_secs(10));
    }

    #[test]
    fn accepts_positive_milliseconds_up_to_the_deadline() {
        for millis in [1, 1000, 10_000, 20_000, 45_000] {
            assert_eq!(
                parse_timeout(Some(&millis.to_string())).unwrap(),
                Duration::from_millis(millis)
            );
        }
    }

    #[test]
    fn refuses_invalid_or_out_of_range_deadlines() {
        for value in [
            "",
            "0",
            "-1",
            "+1",
            "1.5",
            " 1",
            "1 ",
            "45001",
            "18446744073709551616",
        ] {
            let error = parse_timeout(Some(value)).unwrap_err();
            assert!(
                error.contains("TOKENSPEED_HEALTH_TIMEOUT_MS"),
                "{value}: {error}"
            );
        }
    }
}
