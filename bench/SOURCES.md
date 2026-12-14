# Bench data sources
`lab_errors_by_dt.csv` (column `source`, `page_pdf`, `table_fig`, `method`):
- BRE / Butler (2016), *Heat meter accuracy testing: Final report* (UK government), figures 13–15 digitised visually (±0.2 %), tables 15–16.
- AECOM (2016), *An investigation into heat meter measurement errors*, table 14.
- OpenEnergyMonitor community (2024), *Heat meter accuracy testing* forum thread t/27306 and spreadsheet (rows as in column `table_fig`).
Only rows with `quantity == energy_error_pct` enter the layer-B model.
