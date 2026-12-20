// Sends one app's sound to live.py as 16 kHz mono float32.
//
// CallAudio --list                  prints the running apps as JSON
// CallAudio <bundle id> <socket>    sends the app's sound until the socket closes

import AVFoundation
import AppKit
import CoreAudio

let system = AudioObjectID(kAudioObjectSystemObject)

func address(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(
        mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
}

func read<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, into value: inout T) -> Bool {
    var property = address(selector)
    var size = UInt32(MemoryLayout<T>.size)
    return withUnsafeMutablePointer(to: &value) {
        AudioObjectGetPropertyData(object, &property, 0, nil, &size, $0) == noErr
    }
}

/// Finds the app a helper process works for, such as Safari for its separate sound process.
/// macOS has no public call for this.
let responsiblePID: (pid_t) -> pid_t = {
    typealias Function = @convention(c) (pid_t) -> pid_t
    let everyLibrary = UnsafeMutableRawPointer(bitPattern: -2)
    guard let symbol = dlsym(everyLibrary, "responsibility_get_pid_responsible_for_pid") else { return { $0 } }
    return unsafeBitCast(symbol, to: Function.self)
}()

let faceTime = "com.apple.FaceTime"

func executablePath(_ pid: pid_t) -> String {
    var path = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
    proc_pidpath(pid, &path, UInt32(path.count))
    return String(cString: path)
}

/// Returns the Core Audio objects for every process that plays sound for the app.
/// FaceTime calls go through a macOS service that is not linked to the FaceTime app.
func audioProcesses(of bundleID: String) -> [AudioObjectID] {
    var property = address(kAudioHardwarePropertyProcessObjectList)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(system, &property, 0, nil, &size) == noErr else { return [] }
    var objects = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(system, &property, 0, nil, &size, &objects) == noErr else { return [] }
    return objects.filter { object in
        var pid: pid_t = 0
        guard read(object, kAudioProcessPropertyPID, into: &pid) else { return false }
        if bundleID == faceTime, executablePath(pid) == "/usr/libexec/avconferenced" { return true }
        return NSRunningApplication(processIdentifier: responsiblePID(pid))?.bundleIdentifier == bundleID
    }.sorted()
}

/// Records a set of processes. The sound still plays as normal.
final class Capture {
    let processes: [AudioObjectID]
    private(set) var lastSound = Date()
    private var tap = AudioObjectID(kAudioObjectUnknown)
    private var device = AudioObjectID(kAudioObjectUnknown)
    private var callback: AudioDeviceIOProcID?
    private let queue = DispatchQueue(label: "call-audio")

    init?(processes: [AudioObjectID], send: @escaping (AVAudioPCMBuffer) -> Void) {
        self.processes = processes
        let description = CATapDescription(monoMixdownOfProcesses: processes)
        description.isPrivate = true
        description.muteBehavior = .unmuted
        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Verbatim",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceTapListKey: [
                [kAudioSubTapUIDKey: description.uuid.uuidString, kAudioSubTapDriftCompensationKey: true]
            ],
        ]
        var format = AudioStreamBasicDescription()
        guard AudioHardwareCreateProcessTap(description, &tap) == noErr,
            read(tap, kAudioTapPropertyFormat, into: &format),
            AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &device) == noErr,
            let input = AVAudioFormat(streamDescription: &format),
            let output = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: input, to: output)
        else {
            stop()
            return nil
        }
        let created = AudioDeviceCreateIOProcIDWithBlock(&callback, device, queue) { [weak self] _, data, _, _, _ in
            self?.lastSound = Date()
            guard let source = AVAudioPCMBuffer(pcmFormat: input, bufferListNoCopy: data),
                let result = AVAudioPCMBuffer(
                    pcmFormat: output,
                    frameCapacity: AVAudioFrameCount(Double(source.frameLength) * 16000 / input.sampleRate) + 64)
            else { return }
            var supplied = false
            converter.convert(to: result, error: nil) { _, status in
                status.pointee = supplied ? .noDataNow : .haveData
                supplied = true
                return source
            }
            send(result)
        }
        // The first start waits here until the user answers the macOS permission prompt
        guard created == noErr, AudioDeviceStart(device, callback) == noErr else {
            stop()
            return nil
        }
    }

    func stop() {
        if let callback {
            AudioDeviceStop(device, callback)
            AudioDeviceDestroyIOProcID(device, callback)
        }
        if device != kAudioObjectUnknown { AudioHardwareDestroyAggregateDevice(device) }
        if tap != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tap) }
    }
}

func connect(to path: String) -> Int32? {
    var name = sockaddr_un()
    name.sun_family = sa_family_t(AF_UNIX)
    guard path.utf8.count < MemoryLayout.size(ofValue: name.sun_path) else { return nil }
    withUnsafeMutableBytes(of: &name.sun_path) { $0.copyBytes(from: path.utf8) }
    let connection = socket(AF_UNIX, SOCK_STREAM, 0)
    let result = withUnsafePointer(to: &name) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.connect(connection, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    return result == 0 ? connection : nil
}

func send(_ buffer: AVAudioPCMBuffer, to connection: Int32) {
    guard var start = buffer.floatChannelData.map({ UnsafeRawPointer($0[0]) }) else { return }
    var left = Int(buffer.frameLength) * MemoryLayout<Float>.size
    while left > 0 {
        let sent = write(connection, start, left)
        if sent <= 0 { exit(0) }  // live.py has stopped listening
        start += sent
        left -= sent
    }
}

let arguments = CommandLine.arguments
if arguments.count == 2, arguments[1] == "--list" {
    var names = [faceTime: "FaceTime"]  // always listed, because calls can be answered without opening it
    for app in NSWorkspace.shared.runningApplications where app.activationPolicy == .regular {
        if let id = app.bundleIdentifier { names[id] = app.localizedName ?? id }
    }
    let apps = names.map { ["id": $0.key, "name": $0.value] }
        .sorted { $0["name"]!.localizedCaseInsensitiveCompare($1["name"]!) == .orderedAscending }
    FileHandle.standardOutput.write(try JSONEncoder().encode(apps))
    exit(0)
}
guard arguments.count == 3, let connection = connect(to: arguments[2]) else { exit(1) }
signal(SIGPIPE, SIG_IGN)

var capture: Capture?

/// Quits when live.py has gone. Restarts the capture when the app's processes change or it stalls.
func check() {
    var byte: UInt8 = 0
    if recv(connection, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0 {
        capture?.stop()
        exit(0)
    }
    let processes = audioProcesses(of: arguments[1])
    if let current = capture, current.processes == processes, current.lastSound.timeIntervalSinceNow > -2 { return }
    capture?.stop()
    capture = processes.isEmpty ? nil : Capture(processes: processes) { send($0, to: connection) }
}

check()
var processList = address(kAudioHardwarePropertyProcessObjectList)
AudioObjectAddPropertyListenerBlock(system, &processList, .main) { _, _ in check() }
Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in check() }
RunLoop.main.run()
