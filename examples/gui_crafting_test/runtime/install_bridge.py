"""Install the crafting request handler into a task-isolated Netherite source checkout."""

import pathlib
import shutil
import sys

root = pathlib.Path(sys.argv[1]) / "Minecraft/src/main/java/netheritemod"
shutil.copyfile(
    pathlib.Path(__file__).with_name("CraftingEval.java"),
    root / "CraftingEval.java",
)
recorder = root / "Recorder.java"
text = recorder.read_text()
# Socket replies may be produced before the accepting thread starts polling.
# Buffer one reply, including for fast no-op and setup requests.
text = text.replace(
    "final SynchronousQueue<String> resp = new SynchronousQueue<String>();",
    "final java.util.concurrent.ArrayBlockingQueue<String> resp = "
    "new java.util.concurrent.ArrayBlockingQueue<String>(1);",
)
if 'case "craft_eval"' not in text:
    marker = 'case "dumpblocks": case "frame":'
    assert text.count(marker) == 1
    text = text.replace(marker, 'case "craft_eval": ' + marker)
    marker = (
        '        if (r.cmd.equals("frame") || r.cmd.equals("frame_pair")) {'
    )
    assert text.count(marker) == 1
    text = text.replace(
        marker,
        """        if (r.cmd.equals("craft_eval")) {
            try { r.resp.offer(CraftingEval.handle(mc,r.action).toString()); }
            catch (Throwable t) { r.resp.offer(err("craft_eval: " + t)); }
            return;
        }
"""
        + marker,
    )
recorder.write_text(text)

# Correct legacy paths in the pinned 1.11.2 ForgeGradle project.
gradle = root.parents[3] / "build.gradle"
source = gradle.read_text()
source = source.replace(
    "com.github.brandonhoughton:forgegradle:FG_2.2_patched-SNAPSHOT",
    "com.github.brandonhoughton:ForgeGradle:FG_2.2_patched-SNAPSHOT",
).replace(
    "new File('src/main/resources/schemas.index')",
    "file('src/main/resources/schemas.index')",
)
if "java.exclude 'qrl/**'" not in source:
    # The original checkout includes the pre-rename package with the same Forge mod ID.
    marker = 'ext.refMap = "mixins.malmomod.refmap.json"'
    assert source.count(marker) == 1
    source = source.replace(marker, "java.exclude 'qrl/**'\n        " + marker)
gradle.write_text(source)
