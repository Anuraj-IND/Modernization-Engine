import re
from pathlib import Path

# Sample javac output on Windows
stderr = """
C:\\Users\\anura\\Downloads\\Modernization Engine\\phase3_output\\com\\modernization\\v4\\infra\\GhostConnector.java:12: error: ')' or ',' expected
            out.write("LOG: " + msg
                                   ^
C:\\Users\\anura\\Downloads\\Modernization Engine\\phase3_output\\com\\modernization\\v4\\infra\\GhostConnector.java:14: error: 'catch' without 'try'
        catch (IOException e) {
        ^
"""

# The new regex
regex = r"([a-zA-Z]:[^\s:]+\.java|[^\s:]+\.java):(\d+): error: (.+?)(?=\n[^\s:]+\.java:\d+: error:|\Z)"

matches = list(re.finditer(regex, stderr, re.DOTALL))

print(f"Found {len(matches)} matches.")
for match in matches:
    print(f"File: {match.group(1)}")
    print(f"Line: {match.group(2)}")
    print(f"Error: {match.group(3).strip()}")
    print("-" * 20)

if len(matches) == 2:
    print("\nVERIFICATION SUCCESSFUL: Regex correctly parsed Windows paths.")
else:
    print("\nVERIFICATION FAILED: Regex did not match expected errors.")
