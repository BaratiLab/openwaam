# 0.16 development changes

* Default exposed-face evaporation and boiling cap. Both losses enter the energy balance.
* Mode-based efficiency, measured electrical power and material provenance.
* Refine z by default, check bead occupancy and withhold unresolved fusion.
* Optional projected arc shear, explicit droplet impact control and named overrides.
* Use `ThermalConfig.legacy()` for 0.15 grid, boiling and fusion behavior.
  Ordinary GMAW still resolves to 0.8 efficiency.
* Added the installed `openwaam-overrides` command and CLI profile options.
* Experimental development release. The scored campaign remains at
  `campaign-0.14.0`. Development comparisons use previously opened data.
