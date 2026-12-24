[app]
title = Love Heart
package.name = loveheart
package.domain = org.loveheart
source.dir = .
source.include_exts = py,ttf,ttc
version = 0.1
requirements = python3,kivy==2.3.0,numpy
orientation = portrait
fullscreen = 1
android.api = 33
android.minapi = 24
android.ndk_api = 24
android.ndk = 25b
android.skip_update = True
android.archs = arm64-v8a
p4a.branch = develop
p4a.hostpython3_version = 3.11.9

[buildozer]
log_level = 2
warn_on_root = 1
timeout = 3600
