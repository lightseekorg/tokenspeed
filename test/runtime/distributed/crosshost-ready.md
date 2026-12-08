# Two-host native Decode Ready validation

This isolated harness runs the existing TokenSpeed native frontend protocol
across two hosts. It does not validate Dynamo HTTP or service discovery. P and
D1 run on host A; D2 runs on host B. Each actor selects one GPU and starts the
existing engine with two active sequences and a 2048-token KV pool. Use identical
small real checkpoints and native dependencies on both hosts.

The controller exercises local generation on both decode actors, holds two
landing grants, then requires the third request to migrate from D1 to D2. It
checks matching ClaimConfirmed/ExecutorHello, exact greedy continuation, output
ownership and migration stages 1, 2, 3, 4 and 6. Profiling starts after engine
startup and must show serving GPU kernels on every actor. The final analysis
requires matching model/native/Mooncake hashes, two different hostnames, real
Mooncake RDMA startup logs and complete cleanup of test-owned sessions. Host IB
counter changes are supporting evidence only because other workloads can change
them. No transfer backend replacement is used.

## Network requirements

Use each host's actual get_local_ip_by_remote result. The PD path does not use
TOKENSPEED_HOST_IP as an override for that function. Plan addresses are IPv4.

- B must reach A's three D2 frontend ports; all nine frontend ports bind on A.
- Both hosts must reach the peer Ready control ports.
- B must reach the P bootstrap port on A.
- Both hosts must reach Mooncake's dynamically allocated control/RDMA endpoints.
  The configured IB devices and underlying fabric must support real transfer.
- Each actor uses additional host-local ports for its standalone TP1 deployment.

## Plan

All fields are required. Replace the example addresses, paths, GPUs and port
range with validated values. Generate the control key using
`python -c 'import secrets; print(secrets.token_hex(32))'`. Keep the plan private;
it contains the shared control key. Paths can differ between hosts; model bytes
must match. The pythonpath value may contain colon-separated package roots.
The work directories and controller artifact directory must not already exist.

```json
{
  "controller_host": "192.0.2.10",
  "frontend_port_base": 22100,
  "bootstrap_port": 22120,
  "d1_control_port": 22121,
  "d2_control_port": 22122,
  "control_key": "REPLACE_WITH_64_HEX_CHARACTERS",
  "execution": "eager",
  "ready_pool_max_transfer_bytes": 67108864,
  "startup_timeout_s": 900,
  "test_timeout_s": 180,
  "actor_timeout_s": 1200,
  "actors": {
    "p": {
      "host": "192.0.2.10",
      "gpu": "0",
      "python": "/isolated/venv/bin/python",
      "pythonpath": "/isolated/tokenspeed/python",
      "model": "/isolated/tiny-moe",
      "work_dir": "/isolated/run/p",
      "engine_args": ["--moe-backend", "flashinfer_cutlass"]
    },
    "d1": {
      "host": "192.0.2.10",
      "gpu": "1",
      "python": "/isolated/venv/bin/python",
      "pythonpath": "/isolated/tokenspeed/python",
      "model": "/isolated/tiny-moe",
      "work_dir": "/isolated/run/d1",
      "engine_args": ["--moe-backend", "flashinfer_cutlass"]
    },
    "d2": {
      "host": "192.0.2.20",
      "gpu": "0",
      "python": "/isolated/venv/bin/python",
      "pythonpath": "/isolated/tokenspeed/python",
      "model": "/isolated/tiny-moe",
      "work_dir": "/isolated/run/d2",
      "engine_args": ["--moe-backend", "flashinfer_cutlass"]
    }
  }
}
```

Set ready_pool_max_transfer_bytes explicitly for the model and topology. It is
the total pool budget in bytes; the native ReadyPool divides it by twice the
number of decode replica endpoints to reserve each replica's import and export
shares. Transfers copy whole cache pages. For example, four endpoints divide
64 MiB into 8 MiB shares, too small for a Qwen3-4B 9 MiB KV parent even for a
14-token prompt; 256 MiB gives 32 MiB shares. Old plans omitting this field retain
the original 64 MiB tiny-fixture budget. Budget changes do not weaken the actual
cross-host claim, complete migration or output comparison requirements.

The additional engine arguments are for explicit compatible backends, IB device
selection or checkpoint quantization. Keep all three actors' numerical choices
identical. Do not override the harness's topology, frontend, capacity or transfer
arguments. CUDA graph validation is a separate run with execution=cuda_graph;
eager is the recommended initial network check.

## Run and collect

Source the matching runtime environment on each host. Copy the script and plan
to both hosts, and run validate-plan before allocating a GPU. Invoke each command
with that host's isolated Python. The script starts no remote processes itself.

```sh
python test_pd_wire_crosshost_ready.py validate-plan --plan plan.json
python test_pd_wire_crosshost_ready.py controller --plan plan.json --artifact-dir /isolated/controller
```

Wait for CONTROLLER_LISTENING in the controller log, then start P and D1 on A
and D2 on B. Run them in independently supervised jobs and retain their PIDs.

```sh
python test_pd_wire_crosshost_ready.py actor --plan plan.json --role p
python test_pd_wire_crosshost_ready.py actor --plan plan.json --role d1
python test_pd_wire_crosshost_ready.py actor --plan plan.json --role d2
```

After the controller exits, send SIGTERM to those three actor supervisor PIDs.
Each actor shuts down only its own engine session, waits up to 35 seconds and
kills surviving members of that session. A hard actor timeout also cleans up.
Do not kill processes by name or alter other services. Wait for each after.json
before collecting its work directory. Copy the complete P/D1/D2 work directories
to /isolated/controller/actors/p, /isolated/controller/actors/d1 and
/isolated/controller/actors/d2, then run:

```sh
python test_pd_wire_crosshost_ready.py analyze --plan plan.json --artifact-dir /isolated/controller
```

Only CROSSHOST_VALIDATION_PASSED and report status=passed mean all requested
native evidence was checked. NATIVE_VALIDATION_PASSED still requires collecting
remote traces, backend evidence and cleanup results. A syntax or offline helper
test does not validate cross-host serving.
