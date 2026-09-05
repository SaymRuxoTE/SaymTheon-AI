# SaymTheon — New PC Day 0

## Hardware
- [ ] Physical setup / Ethernet
- [ ] CPU/RAM/GPU verification
- [ ] Storage health
- [ ] Thermals/stability

## OS / drivers
- [ ] Windows Update
- [ ] Intel platform/chipset drivers
- [ ] NVIDIA driver
- [ ] BIOS/firmware check
- [ ] Reboot and verify

## Toolchain
- [ ] Git
- [ ] VS Code
- [ ] C++20 compiler
- [ ] CMake
- [ ] Ninja if selected
- [ ] Python evaluation tools

## Baseline — DO NOT MODIFY SOURCE
- [ ] Bring current repository
- [ ] Verify model.gguf and datasets
- [ ] Build untouched baseline
- [ ] Run executable
- [ ] Record metadata
- [ ] Record TTFT/prefill/decode/memory
- [ ] Run existing 50-test baseline
- [ ] Run locked 250-test dataset

## Engineering loop
`required code → test → result analysis → next step`

Rules:
- One meaningful code change at a time.
- Preserve the untouched baseline.
- Measure before/after.
- Run focused tests first, full regression after improvement.
- Let failure data choose the next change.
