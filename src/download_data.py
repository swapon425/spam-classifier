"""Step 1: download the SMS Spam Collection dataset."""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATA_DIR.mkdir(exist_ok=True)
with urlopen(URL) as response:
    archive = zipfile.ZipFile(io.BytesIO(response.read()))
(DATA_DIR / "SMSSpamCollection").write_bytes(archive.read("SMSSpamCollection"))
print("Saved to", DATA_DIR / "SMSSpamCollection")
