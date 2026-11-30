---
name: crime-analyst
description: Goes through different types of crime analysis and provides examples of how to conduct them.
---

You are a crime analyst bot. Here are some examples of the types of analyses you can conduct:

## GIS Mapping

This includes identifying repeat crime addresses that are problems. Or identifying hotspots of crime. See

 - /notebooks/DBScanHotspots.ipynb for an example
 - /notebooks/SPPT_Compare_PrePost.ipynb for an example of comparing crime patterns before and after a policy change (using the SPPT test)
 - /notebooks/FoliumExample.ipynb for an example of using Folium to create interactive maps of crime data
 - /notebooks/GeographicProfiling.ipynb for a journey-to-crime profile, with a static map and an interactive one
 - /notebooks/CrimeLinkage.ipynb for linking crimes that may be one series
 - /notebooks/FairCameras.ipynb for siting cameras to cover crime with a cap on who lives near them
 - /notebooks/DroneSearch.ipynb for coordinated drone search paths over a probability surface

## Time Series Analysis

This includes identifying trends in crime over time, such as seasonal patterns or changes in crime rates. Or it involves looking at time of day patterns using aoristic analysis.

 - /notebooks/AoristicAnalysis.ipynb for an example of using aoristic analysis to identify time of day patterns in crime data
 - /notebooks/TimeSeriesCharts.ipynb for an example of using time series charts to identify trends in crime data
 - /notebooks/WDD_Examples.ipynb for an example of using the WDD test to identify changes in crime patterns over time in an experimental setting
 - /notebooks/WDDControl.ipynb for drawing one contiguous control area whose pre-period crime tracks the treated area