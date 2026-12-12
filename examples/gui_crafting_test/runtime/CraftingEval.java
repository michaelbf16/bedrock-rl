package netheritemod;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.io.ByteArrayOutputStream;
import java.util.Base64;
import java.util.Map;
import javax.imageio.ImageIO;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.ScaledResolution;
import net.minecraft.client.gui.inventory.GuiContainer;
import net.minecraft.client.gui.inventory.GuiCrafting;
import net.minecraft.client.gui.inventory.GuiInventory;
import net.minecraft.client.shader.Framebuffer;
import net.minecraft.entity.player.EntityPlayer;
import net.minecraft.inventory.ClickType;
import net.minecraft.inventory.Container;
import net.minecraft.inventory.ContainerPlayer;
import net.minecraft.inventory.Slot;
import net.minecraft.item.Item;
import net.minecraft.item.ItemStack;
import net.minecraft.nbt.JsonToNBT;
import net.minecraft.nbt.NBTTagCompound;
import net.minecraft.nbt.NBTTagList;
import net.minecraft.nbt.NBTTagString;
import net.minecraft.util.ScreenShotHelper;
import net.minecraft.util.math.BlockPos;

public final class CraftingEval {
  private static final int HAND = -1;
  private final Minecraft mc;
  private final EntityPlayer player;
  private final GuiContainer gui;
  private final Container container;
  private final ScaledResolution sr;
  private final int itemId, desired, targetMeta;
  private final int[] credits;
  private int handCredit, mx, my;

  private CraftingEval(Minecraft client, JsonObject spec, JsonObject previous) throws Exception {
    mc = client;
    player = mc.player;
    int index = spec.get("case_index").getAsInt();
    int[] yaws = {0, 3, -3, 6, -6};
    player.setPositionAndRotation(0.5, 4.0, 0.5, yaws[index % 5], 22F);
    player.lastTickPosX = player.prevPosX = 0.5;
    player.lastTickPosY = player.prevPosY = 4.0;
    player.lastTickPosZ = player.prevPosZ = 0.5;
    player.rotationYaw = player.prevRotationYaw = yaws[index % 5];
    player.rotationPitch = player.prevRotationPitch = 22;
    player.inventory.clear();
    player.inventory.currentItem = 0;
    player.inventory.setItemStack(ItemStack.EMPTY);
    player.inventoryContainer = new ContainerPlayer(player.inventory, false, player);
    gui = spec.get("grid_size").getAsInt() == 2
        ? new GuiInventory(player)
        : new GuiCrafting(player.inventory, mc.world, new BlockPos(0, 4, 2));
    sr = new ScaledResolution(mc);
    gui.setWorldAndResolution(mc, sr.getScaledWidth(), sr.getScaledHeight());
    mc.currentScreen = gui;
    mc.inGameHasFocus = false;
    container = gui.inventorySlots;
    credits = new int[container.inventorySlots.size()];
    itemId = spec.get("item_id").getAsInt();
    desired = spec.get("wanted").getAsInt();
    targetMeta = spec.has("target_meta") ? spec.get("target_meta").getAsInt() : -1;
    if (previous == null) {
      for (JsonElement element : spec.getAsJsonArray("inventory")) {
        JsonObject entry = element.getAsJsonObject();
        String name = entry.get("item").getAsString();
        Item item = Item.getByNameOrId("minecraft:" + name);
        if (item == null)
          throw new IllegalArgumentException("unknown item " + name);
        ItemStack stack = new ItemStack(item, entry.get("count").getAsInt(),
            entry.has("meta") ? entry.get("meta").getAsInt() : 0);
        if ("written_book".equals(name)) {
          NBTTagCompound book = new NBTTagCompound();
          book.setString("title", "Native");
          book.setString("author", player.getName());
          book.setInteger("generation", 0);
          NBTTagList pages = new NBTTagList();
          pages.appendTag(new NBTTagString("{\"text\":\"native\"}"));
          book.setTag("pages", pages);
          stack.setTagCompound(book);
        } else if (entry.has("native_nbt")
            && "patterned_banner".equals(entry.get("native_nbt").getAsString())) {
          stack.setTagCompound(JsonToNBT.getTagFromJson(
              "{BlockEntityTag:{Base:0,Patterns:[{Pattern:\"bs\",Color:15}]}}"));
        }
        player.inventory.setInventorySlotContents(entry.get("slot").getAsInt(), stack);
      }
      // Vanilla centers the pointer when opening either crafting GUI.
      mx = sr.getScaledWidth() / 2;
      my = sr.getScaledHeight() / 2;
    } else {
      for (Map.Entry<String, JsonElement> e : previous.getAsJsonObject("slots").entrySet()) {
        int slot = Integer.parseInt(e.getKey());
        ItemStack stack = new ItemStack(JsonToNBT.getTagFromJson(e.getValue().getAsString()));
        if (slot == HAND)
          player.inventory.setItemStack(stack);
        else
          container.getSlot(slot).putStack(stack);
      }
      for (Map.Entry<String, JsonElement> e : previous.getAsJsonObject("credits").entrySet()) {
        int slot = Integer.parseInt(e.getKey());
        if (slot == HAND)
          handCredit = e.getValue().getAsInt();
        else
          credits[slot] = e.getValue().getAsInt();
      }
      mx = previous.get("mx").getAsInt();
      my = previous.get("my").getAsInt();
    }
  }

  private boolean goalItem(ItemStack stack) {
    return !stack.isEmpty() && Item.getIdFromItem(stack.getItem()) == itemId
        && (targetMeta < 0 || stack.getMetadata() == targetMeta);
  }
  private static boolean same(ItemStack a, ItemStack b) {
    return !a.isEmpty() && !b.isEmpty() && ItemStack.areItemsEqual(a, b)
        && ItemStack.areItemStackTagsEqual(a, b);
  }
  private void click(JsonObject action) {
    JsonArray xy = action.getAsJsonArray("coordinate");
    int px = (int) Math.rint(xy.get(0).getAsDouble() * (mc.displayWidth - 1) / 1000.);
    int py = (int) Math.rint(xy.get(1).getAsDouble() * (mc.displayHeight - 1) / 1000.);
    mx = px * sr.getScaledWidth() / mc.displayWidth;
    my = sr.getScaledHeight() - 1
        - (mc.displayHeight - 1 - py) * sr.getScaledHeight() / mc.displayHeight;
    int x = mx - gui.getGuiLeft(), y = my - gui.getGuiTop();
    int slot = -1;
    for (Slot candidate : container.inventorySlots) {
      if (candidate.canBeHovered() && x >= candidate.xPos - 1 && x < candidate.xPos + 17
          && y >= candidate.yPos - 1 && y < candidate.yPos + 17) {
        slot = candidate.slotNumber;
        break;
      }
    }
    if (slot == -1 && (x < 0 || y < 0 || x >= gui.getXSize() || y >= gui.getYSize()))
      slot = -999;
    if (slot == -1)
      return;
    ItemStack oldHand = player.inventory.getItemStack().copy();
    ItemStack oldSlot = slot < 0 ? ItemStack.EMPTY : container.getSlot(slot).getStack().copy();
    ItemStack[] oldGrid = null;
    if (slot == 0) {
      oldGrid = new ItemStack[container instanceof ContainerPlayer ? 4 : 9];
      for (int i = 0; i < oldGrid.length; i++)
        oldGrid[i] = container.getSlot(i + 1).getStack().copy();
    }
    int button = "right_click".equals(action.get("action").getAsString()) ? 1 : 0;
    container.slotClick(slot, button, ClickType.PICKUP, player);
    ItemStack hand = player.inventory.getItemStack();
    if (slot < 0) {
      handCredit = Math.max(0, handCredit - (oldHand.getCount() - hand.getCount()));
      return;
    }
    if (slot == 0) {
      if (goalItem(oldSlot) && same(oldSlot, hand)) {
        int gained = hand.getCount() - (same(oldHand, hand) ? oldHand.getCount() : 0);
        handCredit += Math.max(0, gained);
      }
      // Vanilla consumes one item in each contributing grid slot and may leave
      // a different container item or a cloning template behind. Consumed
      // crafted ingredients cease to exist, including their credit.
      for (int i = 0; i < oldGrid.length; i++) {
        ItemStack remaining = container.getSlot(i + 1).getStack();
        int consumed = oldGrid[i].getCount() - remaining.getCount();
        credits[i + 1] = same(oldGrid[i], remaining) && goalItem(remaining)
            ? Math.max(0, credits[i + 1] - Math.max(0, consumed))
            : 0;
      }
      return;
    }
    ItemStack nowSlot = container.getSlot(slot).getStack();
    if (!oldHand.isEmpty() && !oldSlot.isEmpty() && !same(oldHand, oldSlot)) {
      if (same(oldHand, nowSlot) && same(oldSlot, hand)) {
        int was = credits[slot];
        credits[slot] = handCredit;
        handCredit = was;
      }
      return;
    }
    int change = hand.getCount() - oldHand.getCount();
    if (change > 0) {
      int moved = Math.min(change, credits[slot]);
      handCredit += moved;
      credits[slot] -= moved;
    } else if (change < 0) {
      int moved = Math.min(-change, handCredit);
      handCredit -= moved;
      credits[slot] += moved;
    }
  }
  private int hotbarCredit() {
    int total = 0;
    for (Slot s : container.inventorySlots) {
      if (s.inventory == player.inventory && s.getSlotIndex() < 9 && goalItem(s.getStack()))
        total += Math.min(s.getStack().getCount(), credits[s.slotNumber]);
    }
    return total;
  }
  private static void putStack(JsonObject slots, int id, ItemStack s) {
    if (!s.isEmpty())
      slots.addProperty(String.valueOf(id), s.writeToNBT(new NBTTagCompound()).toString());
  }
  private JsonObject save() {
    JsonObject state = new JsonObject(), slots = new JsonObject(), owned = new JsonObject();
    for (Slot s : container.inventorySlots) {
      if (s.slotNumber == 0)
        continue;
      putStack(slots, s.slotNumber, s.getStack());
      if (credits[s.slotNumber] != 0)
        owned.addProperty(String.valueOf(s.slotNumber), credits[s.slotNumber]);
    }
    putStack(slots, HAND, player.inventory.getItemStack());
    if (handCredit != 0)
      owned.addProperty("-1", handCredit);
    state.add("slots", slots);
    state.add("credits", owned);
    state.addProperty("mx", mx);
    state.addProperty("my", my);
    return state;
  }
  private String render() throws Exception {
    Framebuffer fb = mc.getFramebuffer();
    fb.bindFramebuffer(true);
    mc.entityRenderer.renderWorld(1F, System.nanoTime());
    mc.entityRenderer.setupOverlayRendering();
    mc.ingameGUI.renderGameOverlay(1F);
    gui.drawScreen(mx, my, 1F);
    fb.unbindFramebuffer();
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    ImageIO.write(
        ScreenShotHelper.createScreenshot(mc.displayWidth, mc.displayHeight, fb), "png", bytes);
    return Base64.getEncoder().encodeToString(bytes.toByteArray());
  }
  public static JsonObject handle(Minecraft mc, JsonObject payload) throws Exception {
    JsonObject spec = payload.getAsJsonObject("spec");
    CraftingEval session = new CraftingEval(mc, spec, payload.getAsJsonObject("state"));
    for (JsonElement action : payload.getAsJsonArray("actions"))
      session.click(action.getAsJsonObject());
    JsonObject reply = new JsonObject();
    reply.addProperty("ok", true);
    JsonObject state = session.save();
    state.addProperty("case_index", spec.get("case_index").getAsInt());
    reply.add("state", state);
    reply.addProperty("solved", session.hotbarCredit() >= session.desired);
    if (payload.get("render").getAsBoolean())
      reply.addProperty("frame_b64", session.render());
    return reply;
  }
}
