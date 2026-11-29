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

# Verify the CBOR-encoded compiler metadata appended by solc.
# Solidity appends a CBOR-encoded metadata object to every compiled bytecode.
# The last 2 bytes encode the length of that object; the CBOR object itself starts
# with the magic prefix 0xa2 (map with 2 entries) and usually encodes the IPFS hash
# followed by the solc version as "dsolc" + version bytes.
# For solc 0.8.19 the version bytes encoded in the tail are:
#   64736f6c6343  → 'd','s','o','l','c','C' (the literal tag)
#   000813        → 0x00, 0x08, 0x13 = major 0, minor 8, patch 19
#   00            → padding / end byte
# This is the last 8 bytes (16 hex chars) before the 2-byte length trailer.
SOLC_VERSION_TAG = "64736f6c63430008130033"  # 11 bytes: "dsolcC" + 0.8.19 + STOP opcode
bin_hex = iface["bin"]

if SOLC_VERSION_TAG in bin_hex[-40:]:
    print(f"✓ Bytecode contains solc 0.8.19 CBOR version tag in tail.")
else:
    # Hard error — a mismatch here means the wrong compiler version was used
    # or the metadata was stripped. Fail loudly so CI/CD catches it.
    print(f"ERROR: Expected solc 0.8.19 CBOR tag ({SOLC_VERSION_TAG}) not found in bytecode tail.")
    print(f"       Actual tail (last 40 hex chars): ...{bin_hex[-40:]}")
    print("       This likely means the wrong solc version was used. Aborting.")
    # Remove the partially-written artifacts before exiting
    out1.unlink(missing_ok=True)
    out2.unlink(missing_ok=True)
    sys.exit(1)

print("Compilation DONE.")
