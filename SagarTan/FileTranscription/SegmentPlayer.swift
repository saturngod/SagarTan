import AVFoundation
import Observation

/// Plays one segment of the source file, so a transcript line can be checked by ear.
@Observable
final class SegmentPlayer {
    private(set) var playingID: Int?
    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var playerURL: URL?
    @ObservationIgnored private var stopTask: Task<Void, Never>?

    func toggle(_ segment: TranscriptSegment, in url: URL) {
        if playingID == segment.id { return stop() }
        stop()
        if playerURL != url {
            player = try? AVAudioPlayer(contentsOf: url)
            playerURL = url
        }
        guard let player else { return }
        player.currentTime = segment.start
        player.play()
        playingID = segment.id
        stopTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(segment.end - segment.start))
            guard !Task.isCancelled else { return }
            self?.stop()
        }
    }

    func stop() {
        stopTask?.cancel()
        player?.pause()
        playingID = nil
    }
}
