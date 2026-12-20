import csv
import os


class CSVLogger:
    """Appends rows to a csv. On resume, rows with step >= resume_step are dropped
    (they were written after the last checkpoint and will be written again)."""

    def __init__(self, path, columns, resume_step=None):
        self.path, self.columns = path, columns
        if resume_step is not None and os.path.exists(path):
            with open(path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) < resume_step]
            self._write_all(rows)
        elif not os.path.exists(path) or resume_step is None:
            self._write_all([])

    def _write_all(self, rows):
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.columns)
            w.writeheader()
            w.writerows(rows)

    def log(self, row: dict):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.columns).writerow(
                {k: row.get(k, "") for k in self.columns})
            