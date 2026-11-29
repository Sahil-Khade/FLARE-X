"""
Compile AuditLog.sol with solc 0.8.19, EVM target paris.
Updates both contract_artifact.json locations that the logger uses.
"""
import json
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from solcx import compile_source, set_solc_version, get_installed_solc_versions

print("Installed solc versions:", get_installed_solc_versions())

set_solc_version("0.8.19")
print("Using solc 0.8.19")

sol_path = Path(__file__).parent.parent / "backend" / "app" / "blockchain" / "contracts" / "AuditLog.sol"
source = sol_path.read_text(encoding="utf-8")
print(f"Read {sol_path}")

compiled = compile_source(
    source,
    output_values=["abi", "bin"],
    evm_version="paris",
    solc_version="0.8.19",
)

# py-solcx uses '<stdin>:ContractName' as key
contract_id = None
for key in compiled:
    if "AuditLog" in key:
        contract_id = key
        break

if contract_id is None:
    print("ERROR: AuditLog contract not found in compiled output. Keys:", list(compiled.keys()))
    sys.exit(1)

iface = compiled[contract_id]
print(f"Contract key: {contract_id}")
print(f"Bytecode length (hex chars): {len(iface['bin'])}")
print(f"Bytecode tail (last 20 chars): ...{iface['bin'][-20:]}")

artifact = {
    "contractName": "AuditLog",
    "compiler": {
        "version": "0.8.19",
        "evm_target": "paris"
    },
    "abi": iface["abi"],
    "bytecode": "0x" + iface["bin"],
}

# Write to both locations
out1 = Path(__file__).parent.parent / "backend" / "app" / "blockchain" / "contracts" / "contract_artifact.json"
out2 = Path(__file__).parent.parent / "backend" / "app" / "blockchain" / "contract_artifact.json"

out1.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
out2.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

print(f"Written: {out1}")
print(f"Written: {out2}")

# Verify tail – should end with 64736f6c634300081300 for 0.8.19
expected_tail = "64736f6c634300081300"
bin_tail = iface["bin"][-20:]
if bin_tail == expected_tail:
    print(f"✓ Bytecode tail matches solc 0.8.19 marker: {expected_tail}")
else:
    print(f"? Bytecode tail: {bin_tail} (expected {expected_tail} for 0.8.19)")

print("Compilation DONE.")
