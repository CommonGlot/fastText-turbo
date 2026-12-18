"""Resiliparse main-content text of every HTML response in the WARC files, one document per line."""
import glob, sys
from fastwarc.warc import ArchiveIterator, WarcRecordType
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import bytes_to_str, detect_encoding
n = 0
with open(sys.argv[2], "w") as out:
    for f in sorted(glob.glob(sys.argv[1] + "/*.warc.gz")):
        for r in ArchiveIterator(open(f, "rb"), record_types=WarcRecordType.response):
            if "html" not in (r.http_content_type or ""):
                continue
            b = r.reader.read()
            t = extract_plain_text(bytes_to_str(b, detect_encoding(b)), main_content=True)
            t = " ".join(t.split())
            if t:
                out.write(t + "\n"); n += 1
print("docs", n)
