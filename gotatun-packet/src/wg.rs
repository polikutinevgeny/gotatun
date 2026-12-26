// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// This file incorporates work covered by the following copyright and
// permission notice:
//
//   Copyright (c) Mullvad VPN AB. All rights reserved.
//
// SPDX-License-Identifier: MPL-2.0

#![deny(clippy::unwrap_used)]
use core::fmt::{self, Debug};
use core::mem::offset_of;
use core::ops::{Deref, DerefMut};

use eyre::{bail, eyre};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned, little_endian};

use crate::util::size_must_be;
use crate::{Packet, PoD};

#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C, packed)]
pub(crate) struct Wg {
    pub packet_type: little_endian::U32,
    rest: [u8],
}

impl Debug for Wg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wg")
            .field("packet_type", &self.packet_type.get())
            .finish()
    }
}

/// Inclusive range of 32-bit little-endian wire message-type headers (e.g., AmneziaWG H1..H4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgHeaderRange {
    /// Minimum accepted/emitted header value (inclusive).
    pub min: u32,
    /// Maximum accepted/emitted header value (inclusive).
    pub max: u32,
}

impl WgHeaderRange {
    /// A single fixed header value (`value..=value`).
    pub const fn single(value: u32) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    /// Construct a validated inclusive range (`min <= max`).
    pub const fn new(min: u32, max: u32) -> Option<Self> {
        if min <= max {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// Returns `true` if `value` falls within `min..=max`.
    #[inline]
    pub const fn contains(self, value: u32) -> bool {
        value >= self.min && value <= self.max
    }

    /// Returns `true` if two inclusive ranges overlap.
    pub const fn overlaps(self, other: Self) -> bool {
        self.min <= other.max && other.min <= self.max
    }

    /// Map an arbitrary `u64` random value into `min..=max`.
    #[inline]
    pub const fn pick_with(self, random: u64) -> u32 {
        if self.min >= self.max {
            return self.min;
        }
        let span = (self.max as u64 - self.min as u64) + 1;
        self.min + (random % span) as u32
    }
}

/// Wire message-type header ranges for the four WireGuard packet classes.
///
/// Defaults to standard WireGuard (`1`, `2`, `3`, `4`). Custom pairwise-disjoint
/// 32-bit ranges enable AmneziaWG `H1`..`H4` header obfuscation while preserving
/// exact BLAKE2s `MAC1`/`MAC2` computation over the on-wire header bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgHeaders {
    /// Handshake initiation header range (`H1`, standard = `1`).
    pub init: WgHeaderRange,
    /// Handshake response header range (`H2`, standard = `2`).
    pub resp: WgHeaderRange,
    /// Cookie reply header range (`H3`, standard = `3`).
    pub cookie: WgHeaderRange,
    /// Transport data header range (`H4`, standard = `4`).
    pub data: WgHeaderRange,
}

impl WgHeaders {
    /// Standard WireGuard packet type headers (`1`, `2`, `3`, `4`).
    pub const STANDARD: Self = Self {
        init: WgHeaderRange::single(1),
        resp: WgHeaderRange::single(2),
        cookie: WgHeaderRange::single(3),
        data: WgHeaderRange::single(4),
    };

    /// Validate that all four ranges have `min <= max` and are pairwise disjoint.
    pub const fn is_valid(&self) -> bool {
        let ranges = [self.init, self.resp, self.cookie, self.data];
        let mut i = 0;
        while i < ranges.len() {
            if ranges[i].min > ranges[i].max {
                return false;
            }
            let mut j = i + 1;
            while j < ranges.len() {
                if ranges[i].overlaps(ranges[j]) {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        true
    }
}

impl Default for WgHeaders {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// An owned WireGuard [`Packet`] whose [`WgPacketType`] is known. See [`Packet::try_into_wg`].
pub enum WgKind {
    /// An owned [`WgHandshakeInit`] packet.
    HandshakeInit(Packet<WgHandshakeInit>),

    /// An owned [`WgHandshakeResp`] packet.
    HandshakeResp(Packet<WgHandshakeResp>),

    /// An owned [`WgCookieReply`] packet.
    CookieReply(Packet<WgCookieReply>),

    /// An owned [`WgData`] packet.
    Data(Packet<WgData>),
}

impl Debug for WgKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HandshakeInit(_) => f.debug_tuple("HandshakeInit").finish(),
            Self::HandshakeResp(_) => f.debug_tuple("HandshakeResp").finish(),
            Self::CookieReply(_) => f.debug_tuple("CookieReply").finish(),
            Self::Data(_) => f.debug_tuple("Data").finish(),
        }
    }
}

impl From<Packet<WgHandshakeInit>> for WgKind {
    fn from(p: Packet<WgHandshakeInit>) -> Self {
        WgKind::HandshakeInit(p)
    }
}

impl From<Packet<WgHandshakeResp>> for WgKind {
    fn from(p: Packet<WgHandshakeResp>) -> Self {
        WgKind::HandshakeResp(p)
    }
}

impl From<Packet<WgCookieReply>> for WgKind {
    fn from(p: Packet<WgCookieReply>) -> Self {
        WgKind::CookieReply(p)
    }
}

impl From<Packet<WgData>> for WgKind {
    fn from(p: Packet<WgData>) -> Self {
        WgKind::Data(p)
    }
}

impl From<WgKind> for Packet {
    fn from(kind: WgKind) -> Self {
        match kind {
            WgKind::HandshakeInit(packet) => packet.into(),
            WgKind::HandshakeResp(packet) => packet.into(),
            WgKind::CookieReply(packet) => packet.into(),
            WgKind::Data(packet) => packet.into(),
        }
    }
}

/// The first byte of a WireGuard packet. This identifies its type.
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable, PartialEq, Eq, Clone, Copy)]
#[repr(transparent)]
pub struct WgPacketType(pub u8);

impl WgPacketType {
    #![allow(non_upper_case_globals)]

    /// The type discriminant of a [`WgHandshakeInit`] packet.
    pub const HandshakeInit: WgPacketType = WgPacketType(1);

    /// The type discriminant of a [`WgHandshakeResp`] packet.
    pub const HandshakeResp: WgPacketType = WgPacketType(2);

    /// The type discriminant of a [`WgCookieReply`] packet.
    pub const CookieReply: WgPacketType = WgPacketType(3);

    /// The type discriminant of a [`WgData`] packet.
    pub const Data: WgPacketType = WgPacketType(4);
}

/// Header of [`WgData`].
/// See section 5.4.6 of the [whitepaper](https://www.wireguard.com/papers/wireguard.pdf).
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C)]
pub struct WgDataHeader {
    // Little-endian message type (4 for standard WireGuard, or custom H4).
    packet_type: little_endian::U32,

    /// An integer that identifies the WireGuard session for the receiving peer.
    pub receiver_idx: little_endian::U32,

    /// A counter that must be incremented for every data packet to prevent replay attacks.
    pub counter: little_endian::U64,
}

impl WgDataHeader {
    /// Header length
    pub const LEN: usize = size_must_be::<Self>(16);
}

/// WireGuard data packet.
/// See section 5.4.6 of the [whitepaper](https://www.wireguard.com/papers/wireguard.pdf).
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C, packed)]
pub struct WgData {
    /// Data packet header.
    pub header: WgDataHeader,

    /// Data packet payload and tag.
    pub encrypted_encapsulated_packet_and_tag: WgDataAndTag,
}

/// WireGuard data payload with a trailing tag.
///
/// This is essentially a byte slice that is at least [`WgData::TAG_LEN`] long.
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C)]
pub struct WgDataAndTag {
    // Don't access these field directly. The tag is actually at the end of the struct.
    _tag_size: [u8; WgData::TAG_LEN],
    _extra: [u8],
}

/// An encrypted value with an attached Poly1305 authentication tag.
#[derive(Clone, Copy, FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable, PartialEq, Eq)]
#[repr(C)]
pub struct EncryptedWithTag<T: Sized> {
    /// The encrypted value.
    pub encrypted: T,
    /// The Poly1305 authentication tag attached to `encrypted`.
    pub tag: [u8; 16],
}

impl WgData {
    /// Data packet overhead: header and tag, `16+16` bytes.
    pub const OVERHEAD: usize = WgDataHeader::LEN + WgData::TAG_LEN;

    /// Length of the trailing `tag` field, in bytes.
    pub const TAG_LEN: usize = 16;

    /// Strip the tag from the encapsulated packet.
    fn split_encapsulated_packet_and_tag(&self) -> (&[u8], &[u8; WgData::TAG_LEN]) {
        self.encrypted_encapsulated_packet_and_tag
            .split_last_chunk::<{ WgData::TAG_LEN }>()
            .expect("WgDataAndTag is at least TAG_LEN bytes long")
    }

    /// Strip the tag from the encapsulated packet.
    fn split_encapsulated_packet_and_tag_mut(&mut self) -> (&mut [u8], &mut [u8; WgData::TAG_LEN]) {
        self.encrypted_encapsulated_packet_and_tag
            .split_last_chunk_mut::<{ WgData::TAG_LEN }>()
            .expect("WgDataAndTag is at least TAG_LEN bytes long")
    }

    /// Get a reference to the encapsulated packet, without the trailing tag.
    pub fn encrypted_encapsulated_packet(&self) -> &[u8] {
        let (encrypted_encapsulated_packet, _) = self.split_encapsulated_packet_and_tag();
        encrypted_encapsulated_packet
    }

    /// Get a mutable reference to the encapsulated packet, without the trailing tag.
    pub fn encrypted_encapsulated_packet_mut(&mut self) -> &mut [u8] {
        let (encrypted_encapsulated_packet, _) = self.split_encapsulated_packet_and_tag_mut();
        encrypted_encapsulated_packet
    }

    /// Get a reference to the tag of the encapsulated packet.
    ///
    /// Returns None if if the encapsulated packet + tag is less than 16 bytes.
    pub fn tag(&mut self) -> &[u8; WgData::TAG_LEN] {
        let (_, tag) = self.split_encapsulated_packet_and_tag();
        tag
    }

    /// Get a mutable reference to the tag of the encapsulated packet.
    ///
    /// Returns None if if the encapsulated packet + tag is less than 16 bytes.
    pub fn tag_mut(&mut self) -> &mut [u8; WgData::TAG_LEN] {
        let (_, tag) = self.split_encapsulated_packet_and_tag_mut();
        tag
    }

    /// Returns true if the payload is empty.
    pub const fn is_empty(&self) -> bool {
        self.encrypted_encapsulated_packet_and_tag._extra.is_empty()
    }

    /// [`Self::is_empty`]. Keepalive packets are just data packets with no payload.
    pub const fn is_keepalive(&self) -> bool {
        self.is_empty()
    }
}

impl WgDataHeader {
    /// Construct a [`WgDataHeader`] where all fields except `packet_type` are zeroed.
    pub fn new() -> Self {
        Self::new_with_header(WgPacketType::Data.0 as u32)
    }

    /// Construct a [`WgDataHeader`] with a custom 32-bit little-endian wire header.
    pub fn new_with_header(header: u32) -> Self {
        Self {
            packet_type: little_endian::U32::new(header),
            ..WgDataHeader::new_zeroed()
        }
    }

    /// Set `receiver_idx`.
    pub const fn with_receiver_idx(mut self, receiver_idx: u32) -> Self {
        self.receiver_idx = little_endian::U32::new(receiver_idx);
        self
    }

    /// Set `counter`.
    pub const fn with_counter(mut self, counter: u64) -> Self {
        self.counter = little_endian::U64::new(counter);
        self
    }
}

impl Default for WgDataHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for WgDataAndTag {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl DerefMut for WgDataAndTag {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_bytes()
    }
}

/// Trait for fields common to both [`WgHandshakeInit`] and [`WgHandshakeResp`].
pub trait WgHandshakeBase:
    FromBytes + IntoBytes + KnownLayout + Unaligned + Immutable + PoD
{
    /// Length of the handshake packet, in bytes.
    const LEN: usize;

    /// Offset of the `mac1` field.
    /// This is used for getting a byte slice up until `mac1`, i.e. `&packet[..MAC1_OFF]`.
    const MAC1_OFF: usize;

    /// Offset of the `mac2` field.
    /// This is used for getting a byte slice up until `mac2`, i.e. `&packet[..MAC2_OFF]`.
    const MAC2_OFF: usize;

    /// Get `sender_id`.
    fn sender_idx(&self) -> u32;

    /// Get a mutable reference to `mac1`.
    fn mac1_mut(&mut self) -> &mut [u8; 16];

    /// Get a mutable reference to `mac2`.
    fn mac2_mut(&mut self) -> &mut [u8; 16];

    /// Get `mac1`.
    fn mac1(&self) -> &[u8; 16];

    /// Get `mac2`.
    fn mac2(&self) -> &[u8; 16];

    /// Get packet until MAC1. Precisely equivalent to `packet[0..offsetof(packet.mac1)]`.
    #[inline(always)]
    fn until_mac1(&self) -> &[u8] {
        &self.as_bytes()[..Self::MAC1_OFF]
    }

    /// Get packet until MAC2. Precisely equivalent to `packet[0..offsetof(packet.mac2)]`.
    #[inline(always)]
    fn until_mac2(&self) -> &[u8] {
        &self.as_bytes()[..Self::MAC2_OFF]
    }
}

/// WireGuard handshake initialization packet.
/// See section 5.4.2 of the [whitepaper](https://www.wireguard.com/papers/wireguard.pdf).
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C, packed)]
pub struct WgHandshakeInit {
    // Little-endian message type (1 for standard WireGuard, or custom H1).
    packet_type: little_endian::U32,

    /// An integer that identifies the WireGuard session for the initiating peer.
    pub sender_idx: little_endian::U32,

    /// Ephemeral public key of the initiating peer.
    pub unencrypted_ephemeral: [u8; 32],

    /// Encrypted static public key.
    pub encrypted_static: EncryptedWithTag<[u8; 32]>,

    /// A TAI64N timestamp. Used to avoid replay attacks.
    pub timestamp: EncryptedWithTag<[u8; 12]>,

    /// Message authentication code 1.
    pub mac1: [u8; 16],

    /// Message authentication code 2.
    pub mac2: [u8; 16],
}

impl WgHandshakeInit {
    /// Length of the packet, in bytes.
    pub const LEN: usize = size_must_be::<Self>(148);

    /// Construct a [`WgHandshakeInit`] where all fields except `packet_type` are zeroed.
    pub fn new() -> Self {
        Self::new_with_header(WgPacketType::HandshakeInit.0 as u32)
    }

    /// Construct a [`WgHandshakeInit`] with a custom 32-bit little-endian wire header.
    pub fn new_with_header(header: u32) -> Self {
        Self {
            packet_type: little_endian::U32::new(header),
            ..WgHandshakeInit::new_zeroed()
        }
    }
}

impl WgHandshakeBase for WgHandshakeInit {
    const LEN: usize = Self::LEN;
    const MAC1_OFF: usize = offset_of!(Self, mac1);
    const MAC2_OFF: usize = offset_of!(Self, mac2);

    fn sender_idx(&self) -> u32 {
        self.sender_idx.get()
    }

    fn mac1_mut(&mut self) -> &mut [u8; 16] {
        &mut self.mac1
    }

    fn mac2_mut(&mut self) -> &mut [u8; 16] {
        &mut self.mac2
    }

    fn mac1(&self) -> &[u8; 16] {
        &self.mac1
    }

    fn mac2(&self) -> &[u8; 16] {
        &self.mac2
    }
}

impl Default for WgHandshakeInit {
    fn default() -> Self {
        Self::new()
    }
}

/// WireGuard handshake response packet.
/// See section 5.4.3 of the [whitepaper](https://www.wireguard.com/papers/wireguard.pdf).
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C, packed)]
pub struct WgHandshakeResp {
    // Little-endian message type (2 for standard WireGuard, or custom H2).
    packet_type: little_endian::U32,

    /// An integer that identifies the WireGuard session for the responding peer.
    pub sender_idx: little_endian::U32,

    /// An integer that identifies the WireGuard session for the initiating peer.
    pub receiver_idx: little_endian::U32,

    /// Ephemeral public key of the responding peer.
    pub unencrypted_ephemeral: [u8; 32],

    /// A Poly1305 authentication tag generated from an empty message.
    pub encrypted_nothing: EncryptedWithTag<()>,

    /// Message authentication code 1.
    pub mac1: [u8; 16],

    /// Message authentication code 2.
    pub mac2: [u8; 16],
}

impl WgHandshakeResp {
    /// Length of the packet, in bytes.
    pub const LEN: usize = size_must_be::<Self>(92);

    /// Construct a [`WgHandshakeResp`].
    pub fn new(sender_idx: u32, receiver_idx: u32, unencrypted_ephemeral: [u8; 32]) -> Self {
        Self::new_with_header(
            WgPacketType::HandshakeResp.0 as u32,
            sender_idx,
            receiver_idx,
            unencrypted_ephemeral,
        )
    }

    /// Construct a [`WgHandshakeResp`] with a custom 32-bit little-endian wire header.
    pub fn new_with_header(
        header: u32,
        sender_idx: u32,
        receiver_idx: u32,
        unencrypted_ephemeral: [u8; 32],
    ) -> Self {
        Self {
            packet_type: little_endian::U32::new(header),
            sender_idx: sender_idx.into(),
            receiver_idx: receiver_idx.into(),
            unencrypted_ephemeral,
            encrypted_nothing: EncryptedWithTag::new_zeroed(),
            mac1: [0u8; 16],
            mac2: [0u8; 16],
        }
    }
}

impl WgHandshakeBase for WgHandshakeResp {
    const LEN: usize = Self::LEN;
    const MAC1_OFF: usize = offset_of!(Self, mac1);
    const MAC2_OFF: usize = offset_of!(Self, mac2);

    fn sender_idx(&self) -> u32 {
        self.sender_idx.get()
    }

    fn mac1_mut(&mut self) -> &mut [u8; 16] {
        &mut self.mac1
    }

    fn mac2_mut(&mut self) -> &mut [u8; 16] {
        &mut self.mac2
    }

    fn mac1(&self) -> &[u8; 16] {
        &self.mac1
    }

    fn mac2(&self) -> &[u8; 16] {
        &self.mac2
    }
}

/// WireGuard cookie reply packet.
/// See section 5.4.7 of the [whitepaper](https://www.wireguard.com/papers/wireguard.pdf).
#[derive(FromBytes, IntoBytes, KnownLayout, Unaligned, Immutable)]
#[repr(C, packed)]
pub struct WgCookieReply {
    // Little-endian message type (3 for standard WireGuard, or custom H3).
    packet_type: little_endian::U32,

    /// An integer that identifies the WireGuard session for the handshake-initiating peer.
    pub receiver_idx: little_endian::U32,

    /// Number only used once.
    pub nonce: [u8; 24],

    /// An encrypted 16-byte value that identifies the [`WgHandshakeInit`] that this packet is in
    /// response to.
    pub encrypted_cookie: EncryptedWithTag<[u8; 16]>,
}

impl WgCookieReply {
    /// Length of the packet, in bytes.
    pub const LEN: usize = size_must_be::<Self>(64);

    /// Construct a [`WgCookieReply`] where all fields except `packet_type` are zeroed.
    pub fn new() -> Self {
        Self::new_with_header(WgPacketType::CookieReply.0 as u32)
    }

    /// Construct a [`WgCookieReply`] with a custom 32-bit little-endian wire header.
    pub fn new_with_header(header: u32) -> Self {
        Self {
            packet_type: little_endian::U32::new(header),
            ..Self::new_zeroed()
        }
    }
}

impl Default for WgCookieReply {
    fn default() -> Self {
        Self::new()
    }
}

impl Packet {
    /// Try to cast to a WireGuard packet while sanity-checking standard packet type and size.
    pub fn try_into_wg(self) -> eyre::Result<WgKind> {
        self.try_into_wg_with_headers(&WgHeaders::STANDARD)
    }

    /// Try to cast to a WireGuard packet while sanity-checking custom wire header ranges and size.
    pub fn try_into_wg_with_headers(self, headers: &WgHeaders) -> eyre::Result<WgKind> {
        let wg = Wg::ref_from_bytes(self.as_bytes())
            .map_err(|_| eyre!("Not a wireguard packet, too small."))?;

        let len = wg.as_bytes().len();
        let header = wg.packet_type.get();
        if headers.init.contains(header) && len == WgHandshakeInit::LEN {
            Ok(WgKind::HandshakeInit(self.cast()))
        } else if headers.resp.contains(header) && len == WgHandshakeResp::LEN {
            Ok(WgKind::HandshakeResp(self.cast()))
        } else if headers.cookie.contains(header) && len == WgCookieReply::LEN {
            Ok(WgKind::CookieReply(self.cast()))
        } else if headers.data.contains(header) && len >= WgData::OVERHEAD {
            Ok(WgKind::Data(self.cast()))
        } else {
            bail!("Not a wireguard packet, bad type/size.");
        }
    }
}

impl Debug for WgPacketType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            &WgPacketType::HandshakeInit => "HandshakeInit",
            &WgPacketType::HandshakeResp => "HandshakeResp",
            &WgPacketType::CookieReply => "CookieReply",
            &WgPacketType::Data => "Data",

            WgPacketType(t) => return Debug::fmt(t, f),
        };

        f.debug_tuple(name).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wg_header_range_validation_and_picking() {
        assert_eq!(WgHeaderRange::new(10, 5), None);
        let range = WgHeaderRange::new(100, 105).expect("valid range");
        assert!(!range.contains(99));
        assert!(range.contains(100));
        assert!(range.contains(105));
        assert!(!range.contains(106));
        for r in [0u64, 1, 5, 6, 17, u64::MAX] {
            assert!(range.contains(range.pick_with(r)));
        }

        let full = WgHeaderRange::new(0, u32::MAX).expect("full u32 range");
        assert_eq!(full.pick_with(0), 0);
        assert_eq!(full.pick_with(u64::from(u32::MAX)), u32::MAX);

        assert!(WgHeaders::STANDARD.is_valid());

        let overlapping = WgHeaders {
            init: WgHeaderRange::new(10, 20).expect("valid"),
            resp: WgHeaderRange::new(20, 30).expect("valid"),
            cookie: WgHeaderRange::single(40),
            data: WgHeaderRange::single(50),
        };
        assert!(!overlapping.is_valid());

        let inverted = WgHeaders {
            init: WgHeaderRange { min: 20, max: 10 },
            ..WgHeaders::STANDARD
        };
        assert!(!inverted.is_valid());
    }
}
