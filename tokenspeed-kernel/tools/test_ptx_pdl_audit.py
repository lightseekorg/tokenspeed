"""Tests for the standalone standard-library PTX ordering audit helper."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

import ptx_pdl_audit
from ptx_pdl_audit import (
    AuditStatus,
    audit_ordering,
    build_cfg,
    main,
    opcode_matches,
    parse_ptx,
)

FIXTURES = Path(__file__).parent / "fixtures"


class PtxPdlAuditTest(unittest.TestCase):
    def test_wait_on_both_predicated_branch_paths_passes(self) -> None:
        source = (FIXTURES / "pdl_wait_dominates_release.ptx").read_text()
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.NO_FINDING)
        self.assertEqual(result.findings, ())
        self.assertEqual(result.violations, ())

    def test_predicated_exit_early_path_without_wait_is_reported_with_witness(
        self,
    ) -> None:
        source = (FIXTURES / "pdl_wait_bypass_predicated_branch.ptx").read_text()
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [13])
        witness = result.warnings[0].witness_path
        self.assertEqual([step.line for step in witness], [8, 13])
        self.assertEqual(witness[0].edge, "taken")
        self.assertEqual(witness[-1].edge, "target")

    def test_cfg_includes_branch_target_and_predicated_fallthrough(self) -> None:
        source = (FIXTURES / "pdl_wait_bypass_predicated_branch.ptx").read_text()
        instructions, labels = parse_ptx(source)
        blocks = build_cfg(instructions, labels)
        branch_block = next(
            block for block in blocks if block.instructions[-1].opcode == "bra"
        )
        self.assertEqual(len(branch_block.successors), 2)

    def test_parse_opcodes_with_double_colon_modifiers(self) -> None:
        source = """
        tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 64;
        tcgen05.fence::before_thread_sync; mbarrier.arrive.release.cta.shared::cta.b64 [%r2], %r3;
        tcgen05.wait::ld.sync.aligned;
        fence.proxy.async.shared::cta;
        ld.global.nc.L1::evict_first.b32 %r4, [%rd1];
        """
        instructions, _ = parse_ptx(source)
        self.assertEqual(
            [inst.opcode for inst in instructions],
            [
                "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
                "tcgen05.fence::before_thread_sync",
                "mbarrier.arrive.release.cta.shared::cta.b64",
                "tcgen05.wait::ld.sync.aligned",
                "fence.proxy.async.shared::cta",
                "ld.global.nc.L1::evict_first.b32",
            ],
        )
        self.assertTrue(opcode_matches(instructions[0].opcode, "tcgen05.alloc"))
        self.assertFalse(opcode_matches("tcgen05.alloc_other", "tcgen05.alloc"))
        self.assertFalse(
            opcode_matches("tcgen05.dealloc.cta_group::1", "tcgen05.alloc")
        )

    def test_tcgen05_alloc_contract_flags_bypassed_wait(self) -> None:
        source = (FIXTURES / "tcgen05_alloc_before_gdc_wait.ptx").read_text()
        result = audit_ordering(source, contract="tcgen05-alloc-after-gdc-wait")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [14])
        witness = result.warnings[0].witness_path
        self.assertEqual([step.line for step in witness], [11, 14])
        self.assertIn("potential contract violation", result.warnings[0].reason)
        self.assertIn("not a proven GPU concurrency bug", result.warnings[0].reason)

    def test_tcgen05_alloc_contract_flags_unconditional_alloc_before_wait(self) -> None:
        source = (
            FIXTURES / "tcgen05_alloc_unconditional_before_gdc_wait.ptx"
        ).read_text()
        result = audit_ordering(source, contract="tcgen05-alloc-after-gdc-wait")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [7])
        witness = result.warnings[0].witness_path
        self.assertEqual([step.line for step in witness], [7])
        self.assertEqual(witness[0].edge, "target")

    def test_warning_cli_describes_potential_contract_violation(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                [
                    "--contract",
                    "pdl-wait-before-release",
                    str(FIXTURES / "pdl_wait_bypass_predicated_branch.ptx"),
                ]
            )
        self.assertEqual(code, 1)
        output = stdout.getvalue()
        self.assertIn("potential contract violation", output)
        self.assertIn("does not prove a GPU concurrency bug", output)

    def test_predicate_refinement_state_limit_returns_inconclusive(self) -> None:
        source = (FIXTURES / "pdl_wait_bypass_predicated_branch.ptx").read_text()
        with mock.patch.object(ptx_pdl_audit, "_MAX_REFINED_STATES", 1):
            result = audit_ordering(source, contract="pdl-wait-before-release")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--contract",
                        "pdl-wait-before-release",
                        str(FIXTURES / "pdl_wait_bypass_predicated_branch.ptx"),
                    ]
                )
        self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
        self.assertNotEqual(result.status, AuditStatus.NO_FINDING)
        self.assertEqual(code, 3)
        self.assertEqual(len(result.inconclusive_findings), 1)
        finding = result.inconclusive_findings[0]
        self.assertIn("exceeded state budget", finding.reason)
        self.assertTrue(finding.witness_path)

    def test_tcgen05_alloc_contract_passes_after_unpredicated_wait(self) -> None:
        source = (FIXTURES / "tcgen05_alloc_after_gdc_wait.ptx").read_text()
        result = audit_ordering(source, contract="tcgen05-alloc-after-gdc-wait")
        self.assertEqual(result.status, AuditStatus.NO_FINDING)
        self.assertEqual(result.findings, ())

    def test_predicated_exit_falls_through_to_release(self) -> None:
        source = (FIXTURES / "pdl_predicated_exit_and_ret_uni.ptx").read_text()
        result = audit_ordering(
            source,
            contract="pdl-wait-before-release",
            function_name="predicated_exit_fallthrough",
        )
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [8])
        witness = result.warnings[0].witness_path
        self.assertEqual([step.line for step in witness], [7, 8])
        self.assertEqual(witness[0].edge, "fallthrough")

    def test_predicated_ret_uni_falls_through_to_release(self) -> None:
        source = (FIXTURES / "pdl_predicated_exit_and_ret_uni.ptx").read_text()
        result = audit_ordering(
            source,
            contract="pdl-wait-before-release",
            function_name="predicated_ret_uni_fallthrough",
        )
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [15])
        witness = result.warnings[0].witness_path
        self.assertEqual([step.line for step in witness], [14, 15])
        self.assertEqual(witness[0].edge, "fallthrough")

    def test_unpredicated_ret_uni_ignores_unreachable_unsupported_cf(self) -> None:
        source = (FIXTURES / "pdl_predicated_exit_and_ret_uni.ptx").read_text()
        result = audit_ordering(
            source,
            contract="pdl-wait-before-release",
            function_name="ret_uni_hides_unreachable_cf",
        )
        self.assertEqual(result.status, AuditStatus.NO_FINDING)
        self.assertEqual(result.reachable_unsupported_cf, ())
        self.assertEqual(len(result.unreachable_unsupported_cf), 3)
        self.assertEqual(result.violations, ())

    def test_uncorrelated_conditional_join_reports_warning_with_witness(self) -> None:
        source = """
        .visible .entry join_bypass() {
            .reg .pred %p;
            @%p bra SKIP_WAIT;
            griddepcontrol.wait;
            bra JOIN;
        SKIP_WAIT:
            nop;
        JOIN:
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [10])
        self.assertTrue(any(step.line == 4 for step in result.warnings[0].witness_path))

    def test_correlated_conditional_join_is_inconclusive(self) -> None:
        source = (FIXTURES / "pdl_correlated_join_inconclusive.ptx").read_text()
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
        self.assertEqual(result.warnings, ())
        self.assertEqual(len(result.inconclusive_findings), 1)
        finding = result.inconclusive_findings[0]
        self.assertEqual(finding.instruction.line, 12)
        self.assertIn("%p", finding.reason)
        self.assertEqual([step.line for step in finding.witness_path], [8, 11, 12])

    def test_overwritten_predicate_at_join_reports_warning(self) -> None:
        source = """
        .visible .entry overwritten_pred_join() {
            .reg .pred %p;
            setp.ne.u32 %p, %r1, 0;
            @%p bra SKIP_WAIT;
            griddepcontrol.wait;
        SKIP_WAIT:
            setp.eq.u32 %p, %r2, 0;
            @%p bra DONE;
            griddepcontrol.launch_dependents;
        DONE:
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [10])

    def test_complementary_predicated_waits_are_inconclusive(self) -> None:
        source = """
        .visible .entry complementary_waits() {
            .reg .pred %p;
            @%p griddepcontrol.wait;
            @!%p griddepcontrol.wait;
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
        self.assertEqual(len(result.inconclusive_findings), 1)
        self.assertIn("%p", result.inconclusive_findings[0].reason)

    def test_reachable_call_is_inconclusive_with_reachability_path(self) -> None:
        source = (FIXTURES / "pdl_reachable_call_inconclusive.ptx").read_text()
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
        self.assertEqual(len(result.reachable_unsupported_cf), 1)
        item = result.reachable_unsupported_cf[0]
        self.assertEqual(item.instruction.line, 12)
        self.assertTrue(len(item.witness_path) >= 2)

    def test_reachable_indirect_and_indexed_branches_are_inconclusive(self) -> None:
        for body in (
            "bra %r1;",
            "brx.idx %r1, TBL;",
            "bra UNKNOWN_TARGET;",
        ):
            with self.subTest(body=body):
                source = f"""
                .visible .entry k() {{
                    griddepcontrol.wait;
                    {body}
                }}
                """
                result = audit_ordering(source, contract="pdl-wait-before-release")
                self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
                self.assertEqual(len(result.reachable_unsupported_cf), 1)

    def test_multiline_comments_preserve_line_numbers(self) -> None:
        source = """
        .visible .entry commented() {
            /* multi-line comment
               griddepcontrol.launch_dependents;
            */
            griddepcontrol.wait;
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.NO_FINDING)

    def test_trailing_label_and_extern_decl_are_handled(self) -> None:
        source = """
        .extern .func helper();
        .visible .entry k() {
            .reg .pred %p;
            @%p bra DONE;
            griddepcontrol.wait;
            griddepcontrol.launch_dependents;
        DONE:
        }
        """
        result = audit_ordering(
            source, contract="pdl-wait-before-release", function_name="k"
        )
        self.assertEqual(result.status, AuditStatus.NO_FINDING)

    def test_cli_requires_explicit_contract_or_custom_ops(self) -> None:
        ptx = str(FIXTURES / "pdl_wait_bypass_predicated_branch.ptx")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            main([ptx])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("not assumed to be universal for PDL", stderr.getvalue())

    def test_cli_exit_codes_distinguish_no_finding_warning_and_inconclusive(
        self,
    ) -> None:
        cases = [
            (
                [
                    "--contract",
                    "pdl-wait-before-release",
                    str(FIXTURES / "pdl_wait_dominates_release.ptx"),
                ],
                0,
                "NO_FINDING",
            ),
            (
                [
                    "--contract",
                    "pdl-wait-before-release",
                    str(FIXTURES / "pdl_wait_bypass_predicated_branch.ptx"),
                ],
                1,
                "WARNING",
            ),
            (
                [
                    "--contract",
                    "tcgen05-alloc-after-gdc-wait",
                    str(FIXTURES / "tcgen05_alloc_before_gdc_wait.ptx"),
                ],
                1,
                "WARNING",
            ),
            (
                [
                    "--contract",
                    "tcgen05-alloc-after-gdc-wait",
                    str(FIXTURES / "tcgen05_alloc_after_gdc_wait.ptx"),
                ],
                0,
                "NO_FINDING",
            ),
            (
                [
                    "--contract",
                    "pdl-wait-before-release",
                    str(FIXTURES / "pdl_correlated_join_inconclusive.ptx"),
                ],
                3,
                "INCONCLUSIVE",
            ),
            (
                [
                    "--contract",
                    "pdl-wait-before-release",
                    str(FIXTURES / "pdl_reachable_call_inconclusive.ptx"),
                ],
                3,
                "INCONCLUSIVE",
            ),
        ]
        for argv, expected_code, expected_label in cases:
            with self.subTest(argv=argv):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = main(argv)
                self.assertEqual(code, expected_code)
                self.assertIn(expected_label, stdout.getvalue())

    def test_newline_directives_do_not_swallow_following_instructions(self) -> None:
        source = """
        .version 9.0
        .target sm_100a
        .address_size 64
        .visible .entry with_loc() {
            .reg .b32
                %r1;
            .shared .align 4 .b32 tmem_addr;
            .loc 1 42 5
            tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmem_addr], 64;
            .loc 1 43 5
            griddepcontrol.wait;
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="tcgen05-alloc-after-gdc-wait")
        self.assertEqual(result.status, AuditStatus.WARNING)
        self.assertEqual([item.line for item in result.violations], [10])

    def test_parse_ptx_does_not_swallow_after_headers_or_section(self) -> None:
        module_source = (FIXTURES / "pdl_predicated_exit_and_ret_uni.ptx").read_text()
        instructions, _ = parse_ptx(module_source)
        self.assertIn(20, [inst.line for inst in instructions])
        self.assertTrue(
            any(
                inst.line == 20 and inst.opcode == "griddepcontrol.wait"
                for inst in instructions
            )
        )

        weak_and_section = """
        .section .debug_info {
            nop;
        }
        .weak .func helper() {
            griddepcontrol.wait;
            ret.uni;
        }
        .extern .global .u32
            ext_sym;
        griddepcontrol.launch_dependents;
        """
        parsed, _ = parse_ptx(weak_and_section)
        self.assertEqual(
            [inst.opcode for inst in parsed],
            [
                "nop",
                "griddepcontrol.wait",
                "ret.uni",
                "griddepcontrol.launch_dependents",
            ],
        )

    def test_unpredicated_brx_idx_does_not_fall_through_to_warning(self) -> None:
        source = """
        .visible .entry brx_no_fallthrough() {
            .reg .b32 %r1;
            brx.idx %r1, TBL;
        POST_WAIT_JOIN:
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        result = audit_ordering(source, contract="pdl-wait-before-release")
        self.assertEqual(result.status, AuditStatus.INCONCLUSIVE)
        self.assertEqual(result.warnings, ())
        self.assertEqual(len(result.reachable_unsupported_cf), 1)
        self.assertEqual(
            result.reachable_unsupported_cf[0].instruction.opcode, "brx.idx"
        )

    def test_forward_declaration_and_extern_do_not_block_definition_selection(
        self,
    ) -> None:
        source = """
        .extern .func helper();
        .func my_fn();
        .visible .entry only_entry() {
            griddepcontrol.wait;
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        .func my_fn() {
            griddepcontrol.wait;
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        single_entry_with_extern = """
        .extern .func helper();
        .visible .entry only_entry() {
            griddepcontrol.wait;
            griddepcontrol.launch_dependents;
            ret.uni;
        }
        """
        auto = audit_ordering(
            single_entry_with_extern, contract="pdl-wait-before-release"
        )
        self.assertEqual(auto.status, AuditStatus.NO_FINDING)

        by_name = audit_ordering(
            source, contract="pdl-wait-before-release", function_name="my_fn"
        )
        self.assertEqual(by_name.status, AuditStatus.NO_FINDING)

        with self.assertRaisesRegex(ValueError, "has no body"):
            audit_ordering(
                source, contract="pdl-wait-before-release", function_name="helper"
            )

    def test_large_straight_line_block_and_non_cf_predicates_do_not_blow_budget(
        self,
    ) -> None:
        nops = "\n".join("    nop;" for _ in range(20_005))
        straight = (
            ".visible .entry big_straight() {\n"
            f"{nops}\n"
            "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmem], 64;\n"
            "    griddepcontrol.wait;\n"
            "    ret.uni;\n"
            "}\n"
        )
        result_big = audit_ordering(straight, contract="tcgen05-alloc-after-gdc-wait")
        self.assertEqual(result_big.status, AuditStatus.WARNING)

        # 8 sequential diamonds with non-constraint predicated ALU ops + trailing nops.
        parts = [".visible .entry diamonds() {"]
        for i in range(8):
            parts.extend(
                [
                    f"    @%p{i} bra D{i};",
                    f"    @%p{i} add.u32 %r1, %r1, 1;",
                    f"    @%p{i} add.u32 %r1, %r1, 2;",
                    f"D{i}:",
                ]
            )
        parts.extend(["    nop;" for _ in range(100)])
        parts.extend(["    griddepcontrol.launch_dependents;", "    ret.uni;", "}"])
        result_diamonds = audit_ordering(
            "\n".join(parts), contract="pdl-wait-before-release"
        )
        self.assertEqual(result_diamonds.status, AuditStatus.WARNING)

    def test_cli_list_contracts(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(["--list-contracts"])
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("pdl-wait-before-release", output)
        self.assertIn("tcgen05-alloc-after-gdc-wait", output)


if __name__ == "__main__":
    unittest.main()
