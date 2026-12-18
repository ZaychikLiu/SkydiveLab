// Synthetic AppKit-only target. No global input or screen capture.
import AppKit
import CryptoKit

let app = NSApplication.shared
let visible = CommandLine.arguments.contains("--show")
app.setActivationPolicy(visible ? .accessory : .prohibited)

final class Canvas: NSView {
  override func draw(_ dirtyRect: NSRect) {
    NSColor.white.setFill()
    dirtyRect.fill()
  }
}

final class Library: NSObject {
  let window = NSWindow(
    contentRect: NSRect(x: 0, y: 0, width: 640, height: 384),
    styleMask: visible ? [.titled, .closable] : [.borderless], backing: .buffered, defer: false)
  let title = NSTextField(labelWithString: "Library")
  var root: NSView { window.contentView! }
  var menu: [String: [String]] = [:]
  var folders: [String] = []
  var folder: String?
  var actions: [String] = []

  override init() {
    super.init()
    window.contentView = Canvas(frame: NSRect(x: 0, y: 0, width: 640, height: 384))
    window.title = "SkydiveLab • Synthetic Library"
    window.isReleasedWhenClosed = false
    window.appearance = NSAppearance(named: .aqua)
    window.backgroundColor = .white
    title.frame = NSRect(x: 36, y: 302, width: 570, height: 48)
    title.font = .systemFont(ofSize: 29, weight: .medium)
    title.textColor = .black
    root.addSubview(title)
  }

  func draw(_ heading: String, _ buttons: [String]) {
    for child in root.subviews where child is NSButton { child.removeFromSuperview() }
    title.stringValue = heading
    for (i, label) in buttons.enumerated() {
      let b = NSButton(title: label, target: self, action: #selector(selectButton(_:)))
      b.bezelStyle = .regularSquare
      b.font = .systemFont(ofSize: 22)
      b.frame = NSRect(x: 34 + (i % 2) * 284, y: 196 - (i / 2) * 90, width: 250, height: 64)
      root.addSubview(b)
    }
    root.layoutSubtreeIfNeeded()
  }

  @objc func selectButton(_ sender: NSButton) {
    let name = sender.title
    actions.append(name)
    if name == "Back" {
      folder = nil
      draw("Library", folders)
    } else if folder == nil {
      folder = name
      draw(name, (menu[name] ?? []) + ["Back"])
    } else {
      draw("Viewing " + name, ["Back"])
    }
  }

  func bitmap() -> Data {
    let box = root.bounds
    let rep = root.bitmapImageRepForCachingDisplay(in: box)!
    root.cacheDisplay(in: box, to: rep)
    return rep.representation(using: .png, properties: [:])!
  }

  func handle(_ input: [String: Any]) -> [String: Any] {
    switch input["op"] as? String {
    case "reset":
      menu = input["menu"] as! [String: [String]]
      folders = input["folders"] as! [String]
      actions = []
      folder = nil
      draw("Library", folders)
    case "capture": return ["png": bitmap().base64EncodedString()]
    case "restrict": title.stringValue = "Restricted"
    case "state": return ["actions": actions, "final": title.stringValue]
    case "click":
      guard let x = input["x"] as? Double, let y = input["y"] as? Double,
        (0..<1).contains(x), (0..<1).contains(y),
        let digest = input["digest"] as? String
      else { return ["error": true] }
      let now = SHA256.hash(data: bitmap()).map { String(format: "%02x", $0) }.joined()
      guard now == digest else { return ["changed": true] }
      let p = NSPoint(x: x * root.bounds.width, y: (1 - y) * root.bounds.height)
      if let button = root.hitTest(p) as? NSButton {
        button.performClick(nil)
      } else {
        actions.append("MISS")
      }
    default: return ["error": true]
    }
    return ["ok": true]
  }
}

let ui = Library()
func process(_ line: String) {
  autoreleasepool {
    guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
    else { exit(2) }
    let result = ui.handle(obj)
    var bytes = try! JSONSerialization.data(withJSONObject: result)
    bytes.append(10)
    FileHandle.standardOutput.write(bytes)
  }
}

if visible {
  ui.window.center()
  ui.window.orderFrontRegardless()
  NotificationCenter.default.addObserver(
    forName: NSWindow.willCloseNotification, object: ui.window, queue: .main
  ) { _ in
    exit(0)
  }
  NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
    if event.keyCode == 53 { exit(0) }
    return event
  }
  DispatchQueue.global().async {
    while let line = readLine() {
      DispatchQueue.main.sync { process(line) }
    }
    DispatchQueue.main.async { app.terminate(nil) }
  }
  app.run()
} else {
  while let line = readLine() { process(line) }
}
