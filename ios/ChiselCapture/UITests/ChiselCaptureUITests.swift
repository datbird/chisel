import XCTest

final class ChiselCaptureUITests: XCTestCase {
    private var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
    }

    private func launch(_ arguments: [String] = [], reset: Bool = true) {
        app = XCUIApplication()
        app.launchArguments = (reset ? ["-resetData"] : []) + arguments
        app.launch()
    }

    private func shot(_ name: String) {
        let a = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }

    private func tap(_ element: XCUIElement, timeout: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertTrue(element.waitForExistence(timeout: timeout), "missing \(element)", file: file, line: line)
        element.tap()
    }

    private func see(_ text: String, timeout: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        let match = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", text)).firstMatch
        XCTAssertTrue(match.waitForExistence(timeout: timeout), "not on screen: \(text)", file: file, line: line)
    }

    private func scrollTo(_ text: String) {
        let match = app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", text)).firstMatch
        for _ in 0..<6 where !(match.exists && match.isHittable) { app.swipeUp() }
        XCTAssertTrue(match.exists, "not found by scrolling: \(text)")
    }

    private func back() {
        app.navigationBars.buttons.element(boundBy: 0).tap()
    }

    private func closeSheet() {
        let close = app.buttons["Close"].firstMatch
        let cancel = app.buttons["Cancel"].firstMatch
        if close.waitForExistence(timeout: 3) { close.tap() }
        else if cancel.waitForExistence(timeout: 3) { cancel.tap() }
        else { app.swipeDown(velocity: .fast) }
        XCTAssertTrue(app.buttons["Share or AirDrop"].waitForExistence(timeout: 10))
    }

    func testEveryScreen() {
        launch()
        XCTAssertTrue(app.staticTexts["noCaptures"].waitForExistence(timeout: 20))
        shot("01-home-empty")

        // Video
        tap(app.buttons["mode-video"])
        XCTAssertTrue(app.buttons["record"].waitForExistence(timeout: 15))
        sleep(2)
        shot("02-video-ready")
        tap(app.buttons["record"])
        sleep(4)
        shot("03-video-recording")
        tap(app.buttons["stop"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        sleep(2)
        shot("04-review-video")

        // Name, notes, a known size
        let name = app.textFields["name"]
        tap(name)
        name.press(forDuration: 1.2)
        if app.menuItems["Select All"].waitForExistence(timeout: 3) { app.menuItems["Select All"].tap() }
        name.typeText("Kitchen walk")
        tap(app.navigationBars["Review"].buttons["Done"])
        app.swipeUp()
        let notes = app.descendants(matching: .any)["notes"].firstMatch
        tap(notes)
        notes.typeText("Morning light")
        tap(app.navigationBars["Review"].buttons["Done"])
        app.swipeUp()
        tap(app.buttons["Add known size"])
        tap(app.textFields["sizeLabel"])
        app.textFields["sizeLabel"].typeText("floor tile")
        tap(app.textFields["sizeMeters"])
        app.textFields["sizeMeters"].typeText("0.6")
        shot("05-known-size")
        tap(app.navigationBars["Known size"].buttons["Add"])
        see("floor tile")
        shot("06-review-filled")
        app.swipeUp()
        app.swipeUp()
        shot("07-review-bottom")

        // Back home: the edits stuck
        back()
        see("Kitchen walk")

        // Room
        tap(app.buttons["mode-room"])
        XCTAssertTrue(app.buttons["record"].waitForExistence(timeout: 15))
        shot("08-room-ready")
        tap(app.buttons["record"])
        sleep(3)
        shot("09-room-scanning")
        tap(app.buttons["stop"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        see("View 3D room")
        sleep(2)
        shot("10-review-room")
        tap(app.buttons["View 3D room"])
        sleep(3)
        shot("11-room-preview")
        // Quick Look's own button, labeled differently between iOS versions.
        tap(app.buttons.matching(NSPredicate(format: "label ==[c] 'close' OR label ==[c] 'done'")).firstMatch)
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 10))
        back()

        // Object
        tap(app.buttons["mode-subject"])
        XCTAssertTrue(app.buttons["Next"].waitForExistence(timeout: 15))
        sleep(1)
        shot("12-object-aim")
        tap(app.buttons["Next"])
        shot("13-object-box")
        tap(app.buttons["Start capture"])
        XCTAssertTrue(app.buttons["Go around again"].waitForExistence(timeout: 20))
        shot("14-object-loop-done")
        tap(app.buttons["Close"])
        see("Save photos and stop")
        shot("15-object-stop-question")
        tap(app.alerts.buttons["Keep capturing"])
        tap(app.buttons["Finish"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        shot("16-object-building")
        XCTAssertTrue(app.buttons["View 3D model"].waitForExistence(timeout: 30))
        shot("17-review-object")
        back()

        // A throwaway video, so there is something to delete
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        sleep(1)
        tap(app.buttons["stop"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        back()

        // Delete it, after first changing our mind
        shot("18-home-list")
        let row = app.cells.containing(NSPredicate(format: "label BEGINSWITH 'Video '")).firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 10))
        row.swipeLeft()
        tap(app.buttons["Delete"].firstMatch)
        see("Delete this capture?")
        shot("19-delete-confirm")
        tap(app.alerts.buttons["Cancel"])
        XCTAssertTrue(row.exists)
        row.swipeLeft()
        tap(app.buttons["Delete"].firstMatch)
        tap(app.alerts.buttons["Delete"])
        XCTAssertTrue(row.waitForNonExistence(timeout: 10))

        // Save and share the video capture. This leaves a .chiselcap in tmp/Export for the Linux check.
        tap(app.staticTexts["Kitchen walk"])
        tap(app.buttons["Save to Files"])
        XCTAssertTrue(app.buttons["DOCPicker.actionButton"].waitForExistence(timeout: 30), "no Files picker")
        sleep(3)
        shot("20-save-to-files")
        closeSheet()
        tap(app.buttons["Share or AirDrop"])
        sleep(4)
        shot("21-share-sheet")
    }

    func testPhoneWithoutLiDAR() {
        launch(["-demoNoLiDAR"])
        XCTAssertTrue(app.buttons["mode-video"].waitForExistence(timeout: 20))
        XCTAssertFalse(app.buttons["mode-room"].isEnabled)
        XCTAssertFalse(app.buttons["mode-subject"].isEnabled)
        see("Needs a LiDAR scanner")
        shot("30-home-no-lidar")
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        see("Add something of known size")
        shot("31-advice-known-size")
        see("A LiDAR iPhone gives true-scale walls", timeout: 20)
        tap(app.buttons["stop"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        scrollTo("No LiDAR on this phone")
        shot("32-review-no-lidar")
    }

    func testCameraDenied() {
        launch(["-demoCameraDenied"])
        tap(app.buttons["mode-video"])
        see("Camera access is off")
        XCTAssertTrue(app.buttons["Open Settings"].exists)
        shot("40-camera-denied")
        tap(app.buttons["Close"])
        tap(app.buttons["mode-subject"])
        see("Camera access is off")
        tap(app.buttons["Close"])
        XCTAssertTrue(app.staticTexts["noCaptures"].waitForExistence(timeout: 10))
    }

    func testNoSpace() {
        launch(["-demoLowDisk"])
        tap(app.buttons["mode-video"])
        see("Not enough space")
        shot("41-no-space")
        tap(app.buttons["Close"])
        XCTAssertTrue(app.staticTexts["noCaptures"].waitForExistence(timeout: 10))
    }

    // The camera going quiet (a call) ends the take and keeps it.
    func testCameraInterrupted() {
        launch(["-demoInterrupt"])
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        scrollTo("camera was interrupted")
        shot("42-interrupted")
    }

    func testLeavingTheAppKeepsTheRecording() {
        launch()
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        sleep(3)
        XCUIDevice.shared.press(.home)
        sleep(4)
        app.activate()
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        scrollTo("app went to the background")
        shot("43-backgrounded")
    }

    func testAKilledAppRecoversTheRecording() {
        launch()
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        sleep(6)
        app.terminate()
        launch(reset: false)
        let row = app.cells.containing(NSPredicate(format: "label BEGINSWITH 'Video '")).firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 30))
        row.tap()
        scrollTo("The app closed during this capture")
        shot("44-recovered")
    }

    // Large type on the main screens, to catch clipping.
    func testLargeType() {
        launch(["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityL", "-demoNoLiDAR"])
        XCTAssertTrue(app.buttons["mode-video"].waitForExistence(timeout: 20))
        shot("50-large-home")
        tap(app.buttons["mode-video"])
        tap(app.buttons["record"])
        sleep(2)
        shot("51-large-recording")
        tap(app.buttons["stop"])
        XCTAssertTrue(app.navigationBars["Review"].waitForExistence(timeout: 30))
        sleep(2)
        shot("52-large-review")
    }
}
