## What does this change?

## How was it tested?

- [ ] `ruff check .` and `pytest` pass
- [ ] `cd web && npm test && FLOCKFORM_DEMO=1 npm run build` pass (if the website changed)
- [ ] Demo data regenerated (`python -m flockform.web.export_static --demo --out web/demo-data`) if the Python bundle changed
